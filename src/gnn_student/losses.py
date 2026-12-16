"""Teacher-specific losses for the student: CE on pseudo-labels (Eq. 3) and KL distillation (Eq. 4).

Both are averaged over the teacher's node set with per-node weights = teacher confidence
(normalized to mean 1).
"""

from typing import Optional

import torch
import torch.nn.functional as F


def _weighted_mean(per_node: torch.Tensor, weights: Optional[torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
    if weights is None:
        return per_node.mean()
    w = weights.to(per_node.device)[mask]
    return (per_node * (w / w.mean().clamp_min(1e-8))).mean()


def ce_loss(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, weights: Optional[torch.Tensor] = None):
    mask = mask.bool().to(logits.device)
    if not mask.any():
        return torch.tensor(0.0, device=logits.device)
    per_node = F.cross_entropy(logits[mask], labels[mask].long(), reduction="none")
    return _weighted_mean(per_node, weights, mask)


def kd_loss(
    logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    mask: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
):
    """KL(p^T || p^s) with temperature scaling (T^2)."""
    mask = mask.bool().to(logits.device)
    if not mask.any():
        return torch.tensor(0.0, device=logits.device)
    log_p_student = F.log_softmax(logits[mask] / temperature, dim=-1)
    p_teacher = teacher_probs[mask].to(logits.device)
    p_teacher = (p_teacher / p_teacher.sum(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-8)
    per_node = F.kl_div(log_p_student, p_teacher, reduction="none").sum(dim=-1)
    return _weighted_mean(per_node, weights, mask) * (temperature ** 2)
