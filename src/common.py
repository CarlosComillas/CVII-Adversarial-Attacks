"""Provided utilities for the black-box exercises."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

Predictor = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class AttackResult:
    adversarial: torch.Tensor
    original_label: int
    adversarial_label: int
    queries: int
    iterations: int
    l2_distance: float


@torch.no_grad()
def predict_labels(predictor: Predictor, batch: torch.Tensor) -> torch.Tensor:
    """Accept labels [B] or logits [B, K] and return labels."""
    result = predictor(batch)
    return result.argmax(dim=1) if result.ndim == 2 else result


def distance(original: torch.Tensor, candidate: torch.Tensor) -> float:
    return (original - candidate).norm().item()


def is_adversarial(label: int, original: int, target: int | None) -> bool:
    return label != original if target is None else label == target


def check_initial(
    original: torch.Tensor, initial: torch.Tensor, original_label: int,
    initial_label: int, target: int | None,
) -> None:
    if original.shape != initial.shape:
        raise ValueError("Inputs must have the same shape")
    if not in_bounds(original) or not in_bounds(initial):
        raise ValueError("Inputs must be in [0, 1]")
    if target == original_label:
        raise ValueError("Target must differ from the original label")
    if not is_adversarial(initial_label, original_label, target):
        raise ValueError("Initial image must already be adversarial")


def in_bounds(sample: torch.Tensor) -> bool:
    return bool(((sample >= 0) & (sample <= 1)).all())
