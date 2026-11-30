import hashlib
import json
import os

from vllm import SamplingParams

from .config import MAX_CONTEXT, EngineConfig

_INTERLEAVE_CHUNK = 8


def create_engine(model_path, config=None, distributed=False):
    config = config or EngineConfig()

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM

    return LLM(
        model=model_path, dtype="bfloat16", tensor_parallel_size=config.tensor_parallel_size,
        max_model_len=MAX_CONTEXT, max_num_seqs=config.max_num_seqs,
        gpu_memory_utilization=config.gpu_memory_utilization,
        enforce_eager=True, enable_sleep_mode=False, seed=config.seed,
        **({"distributed_executor_backend": "external_launcher"} if distributed else {}),
    )


def derive_seed(*keys, seed):
    text = json.dumps([seed, *keys], separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") % (2**31 - 1)


def request(ids, max_tokens, temperature, top_p, top_k, seed):
    return ids, SamplingParams(
        n=1, temperature=temperature, top_p=top_p, top_k=top_k, min_p=0.0,
        presence_penalty=0.0, repetition_penalty=1.0, max_tokens=max_tokens, seed=seed,
    )


def generate(engine, requests):
    if not requests:
        return []
    ids, params = zip(*requests, strict=True)
    outputs = engine.generate(
        [{"prompt_token_ids": tokens} for tokens in ids],
        sampling_params=list(params), use_tqdm=False,
    )
    return [output.outputs[0] for output in outputs]


def generate_interleaved(engine, *groups):
    order = [
        (group, index)
        for start in range(0, max(map(len, groups)), _INTERLEAVE_CHUNK)
        for group, requests in enumerate(groups)
        for index in range(start, min(start + _INTERLEAVE_CHUNK, len(requests)))
    ]
    outputs = generate(engine, [groups[group][index] for group, index in order])
    results = [[None] * len(requests) for requests in groups]
    for (group, index), output in zip(order, outputs, strict=True):
        results[group][index] = output
    return results


def load_weights(worker, weights):
    worker.model_runner.model.load_weights(iter(weights))
