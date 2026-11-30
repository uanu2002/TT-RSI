from .prompts import THINK_END, balanced_prefix, extract_boxed, visible_solution
from .sampling import generate, request

_BOXED_OPEN = "\n\n\\boxed{"
RECOVERY_SUFFIXES = (THINK_END + _BOXED_OPEN, _BOXED_OPEN)


def recovery_reserve(tokenizer, config):
    return config.answer_recovery_tokens + max(
        len(tokenizer.encode(suffix, add_special_tokens=False)) for suffix in RECOVERY_SUFFIXES
    )


def _recover_answers(engine, tokenizer, prompts, outputs, indices, config):
    requests, kept = [], []
    for index in indices:
        text = outputs[index].text
        suffix = ("" if THINK_END in text else THINK_END) + _BOXED_OPEN
        ids = prompts[index] + list(outputs[index].token_ids) + tokenizer.encode(suffix, add_special_tokens=False)
        max_tokens = min(config.answer_recovery_tokens, config.max_context - len(ids))
        if max_tokens > 0:
            requests.append(request(ids, max_tokens, 0.0, 1.0, -1, None))
            kept.append(index)
    recovered = {}
    for index, output in zip(kept, generate(engine, requests), strict=True):
        content = balanced_prefix(output.text)
        if content is None:
            recovered[index] = (output.text.strip(), output.text)
        else:
            recovered[index] = (content.strip(), content + "}")
    return recovered


def build_references(engine, tokenizer, prompts, outputs, config):
    answers = [extract_boxed(output.text) or "" for output in outputs]
    missing = [index for index, answer in enumerate(answers) if not answer]
    recovered = _recover_answers(engine, tokenizer, prompts, outputs, missing, config)

    references = []
    for index, output in enumerate(outputs):
        text = output.text
        answer, continuation = recovered.get(index, (answers[index], ""))
        if visible_solution(text) and continuation and answer:
            text += _BOXED_OPEN + continuation
        references.append(visible_solution(text) or answer or "")
    return references
