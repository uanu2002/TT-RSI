import argparse
import gc
import json
import os
import random
from itertools import islice
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from tt_rsi import BATCH_SIZE, EngineConfig, InWeightRSI, TrainingConfig, create_engine


def question_stream(questions, seed):
    order = list(questions)
    random.Random(seed).shuffle(order)
    while True:
        yield from order


def parse_args():
    parser = argparse.ArgumentParser(description="Train In-Weight RSI on the unlabeled questions of one benchmark.")
    parser.add_argument("--model", required=True, help="Hugging Face model id or local path")
    parser.add_argument("--dataset", required=True, help="JSON file with a list of question strings")
    parser.add_argument("--output", required=True, help="Directory to save the LoRA adapter")
    parser.add_argument("--updates", type=int, default=TrainingConfig.updates)
    parser.add_argument("--learning-rate", type=float, default=TrainingConfig.learning_rate)
    parser.add_argument("--pipeline", action="store_true",
                        help="Prefetch the next batch's a1 during current rollout generation")
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    return parser.parse_args()


def main():
    args = parse_args()
    questions = json.loads(Path(args.dataset).read_text(encoding="utf-8"))

    config = TrainingConfig(
        learning_rate=args.learning_rate, updates=args.updates, pipeline=args.pipeline, seed=args.seed,
    )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="nccl")
    if dist.get_world_size() != 4:
        raise ValueError("Training requires four ranks sharing one TP4 engine")
    rank = dist.get_rank()
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    engine = create_engine(args.model, EngineConfig(seed=args.seed), distributed=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="flash_attention_2", use_cache=False,
    ).to(torch.device("cuda", int(os.environ["LOCAL_RANK"])))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = InWeightRSI(model, tokenizer, engine, config)
    optimizer = torch.optim.AdamW(
        [p for p in trainer.parameters() if p.requires_grad], lr=config.learning_rate,
        betas=config.adam_betas, eps=config.adam_epsilon, weight_decay=config.weight_decay,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=config.schedule_steps,
    )
    training_engine, _, _, _ = deepspeed.initialize(
        model=trainer, optimizer=optimizer, lr_scheduler=scheduler, dist_init_required=False,
        config={
            "train_batch_size": BATCH_SIZE,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": BATCH_SIZE // dist.get_world_size(),
            "gradient_clipping": config.max_grad_norm,
            "bf16": {"enabled": True},
            "zero_optimization": {"stage": 2, "overlap_comm": True, "contiguous_gradients": True},
        },
    )

    stream = question_stream(questions, args.seed)
    batch = list(islice(stream, BATCH_SIZE))
    for update in range(1, config.updates + 1):
        upcoming = list(islice(stream, BATCH_SIZE)) if update < config.updates else None
        loss = trainer.update(batch, training_engine, next_questions=upcoming)
        if rank == 0:
            print(json.dumps({"update": update, "loss": round(loss, 6)}), flush=True)
        if rank == 0 and (update % config.save_steps == 0 or update == config.updates):
            checkpoint = Path(args.output) / f"checkpoint-{update}"
            trainer.model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
        dist.barrier()
        batch = upcoming

    if rank == 0:
        trainer.model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)
    dist.barrier()
    training_engine.destroy()
    del training_engine, trainer, optimizer, scheduler, model
    gc.collect()
    dist.barrier()
    engine.llm_engine.engine_core.shutdown()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
