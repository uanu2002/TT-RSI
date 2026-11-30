import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model

from .config import BATCH_SIZE, SamplingConfig, TrainingConfig
from .losses import kl, token_weights
from .prompts import build_prompt, encode
from .rollouts import QUESTION_PREFIX, RolloutSampler
from .sampling import load_weights


class InWeightRSI(torch.nn.Module):
    def __init__(self, model, tokenizer, engine, config=None):
        super().__init__()
        self.config = config = config or TrainingConfig()
        torch.manual_seed(config.seed)
        self.model = get_peft_model(model.to(dtype=torch.bfloat16), LoraConfig(
            task_type="CAUSAL_LM", r=config.lora_rank, lora_alpha=config.lora_alpha,
            lora_dropout=0.0, target_modules=list(config.lora_target_modules),
        ))
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        self.tokenizer = tokenizer
        self.engine = engine
        self.sampler = RolloutSampler(
            engine, tokenizer, SamplingConfig(), pipeline=config.pipeline, seed=config.seed,
        )
        total = sum(config.loss_weights)
        self.loss_weights = tuple(weight / total for weight in config.loss_weights)
        self.step = 1
        self._synced_step = 0

    @property
    def device(self):
        return self.model.get_input_embeddings().weight.device

    def _completion_logits(self, prompt_ids, completion):
        ids = torch.tensor([prompt_ids + completion], device=self.device)
        output = self.model(
            input_ids=ids, attention_mask=ids.ne(self.tokenizer.pad_token_id), use_cache=False,
        )
        return output.logits[:, -len(completion) - 1:-1, :]

    def _teacher_logits(self, prompt, completion):
        with torch.no_grad(), self.model.disable_adapter():
            return self._completion_logits(encode(self.tokenizer, prompt, True), completion).clone()

    def _pad(self, ids):
        length = self.sampler.config.student_max_tokens
        pad = self.tokenizer.pad_token_id
        ids = ids[:length] + [pad] * max(0, length - len(ids))
        return ids, torch.tensor([ids], device=self.device).ne(pad)

    def forward(self, question, rollout):
        config = self.config
        answer_prompt = build_prompt(QUESTION_PREFIX + question)
        a1_prompt = build_prompt(question, rollout.a1)
        a2_prompt = build_prompt(question, rollout.a2)
        y0, y0_mask = self._pad(rollout.y0)
        y1, y1_mask = self._pad(rollout.y1)
        divergence = {"temperature": config.kl_temperature, "clip": config.kl_clip}

        answer_student = self._completion_logits(encode(self.tokenizer, answer_prompt, False), y0)
        a1_teacher = self._teacher_logits(a1_prompt, y0)
        a2_teacher = self._teacher_logits(a2_prompt, y0)
        loss_answer = kl(answer_student, a1_teacher, y0_mask, **divergence)
        weights = token_weights(a1_teacher, a2_teacher, config.kl_temperature, config.alpha, config.tau)
        loss_accelerated = kl(answer_student, a2_teacher, y0_mask, weights=weights, **divergence)

        refine_student = self._completion_logits(encode(self.tokenizer, a1_prompt, False), y1)
        refine_teacher = self._teacher_logits(a2_prompt, y1)
        loss_refine = kl(refine_student, refine_teacher, y1_mask, **divergence)

        w_answer, w_refine, w_accelerated = self.loss_weights
        loss_recursive = loss_answer * w_answer + loss_refine * w_refine
        return loss_recursive + loss_accelerated * w_accelerated

    @torch.no_grad()
    def sync(self):
        modules = dict(self.model.named_modules())
        weights = []
        for name, parameter in self.model.named_parameters():
            if self.model.prefix in name or "original_module" in name:
                continue
            value = parameter.detach()
            if name.endswith(".base_layer.weight"):
                layer = modules[name.removesuffix(".base_layer.weight")]
                for adapter in layer.active_adapters:
                    value = (value + layer.get_delta_weight(adapter)).to(parameter.dtype)
            name = name.removeprefix("base_model.model.").replace(".base_layer", "")
            name = name.replace("modules_to_save.default.", "")
            weights.append((name, value.cpu()))
        self.engine.collective_rpc(load_weights, args=(weights,))
        self.engine.reset_prefix_cache()
        self._synced_step = self.step

    def update(self, questions, training_engine, next_questions=None):
        if len(questions) != BATCH_SIZE or (
            self.sampler.pipeline and next_questions is not None and len(next_questions) != BATCH_SIZE
        ):
            raise ValueError(f"Each update requires {BATCH_SIZE} question occurrences")
        if self._synced_step != self.step:
            self.sync()
        training_engine.train()
        rollouts = self.sampler.sample(questions, self.step, next_questions)
        local_size = BATCH_SIZE // dist.get_world_size()
        start = dist.get_rank() * local_size
        total = 0.0
        for question, rollout in zip(
            questions[start:start + local_size], rollouts[start:start + local_size], strict=True,
        ):
            loss = training_engine(question, rollout)
            training_engine.backward(loss)
            training_engine.step()
            total += loss.detach().float().item()
        self.step += 1
        self.sync()
        total = torch.tensor(total, device=self.device)
        dist.all_reduce(total)
        return (total / BATCH_SIZE).item()
