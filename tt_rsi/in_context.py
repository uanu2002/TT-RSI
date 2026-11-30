from typing import NamedTuple

from .config import SEED, SamplingConfig
from .prompts import build_prompt, encode, extract_boxed
from .references import build_references
from .sampling import derive_seed, generate, request


class Chain(NamedTuple):
    attempts: list[str]
    references: list[str]
    answer: str | None


def in_context_rsi(engine, tokenizer, question, attempts=11, seed=SEED, config=None):
    config = config or SamplingConfig()
    texts, references, answer, previous = [], [], None, None
    for attempt in range(attempts):
        ids = encode(tokenizer, build_prompt(question, previous), True)
        max_tokens = min(config.max_generation, config.max_context - len(ids))
        output = generate(engine, [request(
            ids, max_tokens, config.reference_temperature, config.reference_top_p, -1,
            derive_seed(attempt, seed=seed),
        )])[0]
        boxed = extract_boxed(output.text)
        if output.finish_reason == "stop" and boxed:
            answer = boxed
        previous = build_references(engine, tokenizer, [ids], [output], config)[0] or None
        texts.append(output.text)
        references.append(previous or "")
    return Chain(texts, references, answer)
