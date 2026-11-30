import torch
import torch.nn.functional as F


def kl(student, teacher, mask, temperature, clip, weights=None):
    student = F.log_softmax(student / temperature, dim=-1)
    teacher = F.log_softmax(teacher.detach() / temperature, dim=-1)
    terms = F.kl_div(student, teacher, reduction="none", log_target=True).clamp(max=clip)
    if weights is None:
        return terms[mask].sum() / mask.sum().clamp_min(1)
    return (terms.sum(-1) * weights * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def token_weights(first, second, temperature, alpha, tau):
    first = F.softmax(first.float() / temperature, dim=-1)
    second = F.softmax(second.float() / temperature, dim=-1)
    distance = 0.5 * (second - first).abs().sum(-1)
    return (1 - alpha) + (2 * alpha) * (distance / (distance + tau))
