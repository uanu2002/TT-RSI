from typing import NamedTuple

import torch

from .config import SEED
from .prompts import build_prompt, encode
from .references import build_references, recovery_reserve
from .sampling import derive_seed, generate, generate_interleaved, request

QUESTION_PREFIX = "Problem: "


class Rollout(NamedTuple):
    a1: str
    a2: str
    y0: list[int]
    y1: list[int]


class RolloutSampler:
    def __init__(self, engine, tokenizer, config, pipeline=False, seed=SEED):
        self.engine = engine
        self.tokenizer = tokenizer
        self.config = config
        self.pipeline = pipeline
        self.seed = seed
        self.reserve = recovery_reserve(tokenizer, config)
        self._prefetched = None

    def _reference_requests(self, prompts, stage, update):
        config = self.config
        return [
            request(
                ids, min(config.max_generation, config.max_context - len(ids) - self.reserve),
                config.reference_temperature, config.reference_top_p, -1,
                derive_seed(update, stage, index, seed=self.seed),
            )
            for index, ids in enumerate(prompts)
        ]

    def _student_requests(self, prompts, stage, update):
        config = self.config
        return [
            request(
                ids, config.student_max_tokens, config.student_temperature, config.student_top_p,
                config.student_top_k, derive_seed(update, stage, index, seed=self.seed),
            )
            for index, ids in enumerate(prompts)
        ]

    def _references(self, prompts, outputs):
        return build_references(self.engine, self.tokenizer, prompts, outputs, self.config)

    def _encode(self, texts, thinking):
        return [encode(self.tokenizer, text, thinking) for text in texts]

    def _first_prompts(self, questions):
        return [build_prompt(QUESTION_PREFIX + question) for question in questions]

    @torch.no_grad()
    def sample(self, questions, update, next_questions=None):
        questions = list(questions)
        upcoming = list(next_questions) if self.pipeline and next_questions is not None else []
        first_prompts = self._first_prompts(questions)
        a1_prompts = self._encode(first_prompts, thinking=True)
        y0_prompts = self._encode(first_prompts, thinking=False)

        if self.pipeline:
            if self._prefetched is None:
                outputs = generate(self.engine, self._reference_requests(a1_prompts, "a1", update))
                a1 = self._references(a1_prompts, outputs)
            else:
                expected, a1 = self._prefetched
                if expected != questions:
                    raise ValueError("Prefetched a1 belongs to a different batch")
            self._prefetched = None
        else:
            a1_outputs, y0_outputs = generate_interleaved(
                self.engine,
                self._reference_requests(a1_prompts, "a1", update),
                self._student_requests(y0_prompts, "y0", update),
            )
            a1 = self._references(a1_prompts, a1_outputs)
            y0 = [list(output.token_ids) for output in y0_outputs]

        refine_prompts = [build_prompt(q, a) for q, a in zip(questions, a1, strict=True)]
        a2_prompts = self._encode(refine_prompts, thinking=True)
        y1_prompts = self._encode(refine_prompts, thinking=False)

        if self.pipeline:
            upcoming_prompts = self._encode(self._first_prompts(upcoming), thinking=True)
            a2_outputs, y0_outputs, y1_outputs, upcoming_outputs = generate_interleaved(
                self.engine,
                self._reference_requests(a2_prompts, "a2", update),
                self._student_requests(y0_prompts, "y0", update),
                self._student_requests(y1_prompts, "y1", update),
                self._reference_requests(upcoming_prompts, "a1", update + 1),
            )
            a2 = self._references(a2_prompts, a2_outputs)
            y0 = [list(output.token_ids) for output in y0_outputs]
            y1 = [list(output.token_ids) for output in y1_outputs]
            if upcoming:
                self._prefetched = (upcoming, self._references(upcoming_prompts, upcoming_outputs))
        else:
            a2_outputs, y1_outputs = generate_interleaved(
                self.engine,
                self._reference_requests(a2_prompts, "a2", update),
                self._student_requests(y1_prompts, "y1", update),
            )
            a2 = self._references(a2_prompts, a2_outputs)
            y1 = [list(output.token_ids) for output in y1_outputs]
        return [Rollout(*fields) for fields in zip(a1, a2, y0, y1, strict=True)]
