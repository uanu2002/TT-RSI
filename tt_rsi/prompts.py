import re

THINK_END = "</think>"
_BOXED = re.compile(r"\\boxed\s*\{")
_SPECIAL_TOKENS = ("<think>", "<|im_end|>", "<|endoftext|>")

QUESTION_TEMPLATE = (
    "{question}\n\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}."
)
IMPROVEMENT_TEMPLATE = (
    "{question}\n\n"
    "A previous attempt at solving this problem was:\n\n"
    "{previous}\n\n"
    "Please solve the problem independently. "
    "Reason step by step, and put your final answer within \\boxed{{}}."
)


def build_prompt(question, previous=None):
    if previous is None:
        return QUESTION_TEMPLATE.format(question=question)
    return IMPROVEMENT_TEMPLATE.format(question=question, previous=previous)


def encode(tokenizer, message, thinking):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=True, add_generation_prompt=True, enable_thinking=thinking,
    )


def balanced_prefix(text):
    depth = 1
    for end, char in enumerate(text):
        depth += (char == "{") - (char == "}")
        if depth == 0:
            return text[:end]
    return None


def extract_boxed(text):
    text = text.rsplit(THINK_END, 1)[-1]
    for match in reversed(list(_BOXED.finditer(text))):
        content = balanced_prefix(text[match.end():])
        if content is not None:
            return content.strip()
    return None


def visible_solution(text):
    if THINK_END not in text:
        return ""
    text = text.rsplit(THINK_END, 1)[1]
    for token in _SPECIAL_TOKENS:
        text = text.replace(token, "")
    return text.strip()
