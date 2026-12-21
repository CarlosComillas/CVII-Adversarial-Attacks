"""Exercise 5: orthogonal Boundary Attack, inspired by the extra exam."""

import torch

from src.common import (
    AttackResult, Predictor, check_initial, distance, is_adversarial, predict_labels,
)


def orthogonal_proposals(
    source: torch.Tensor, current: torch.Tensor, delta: float, count: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return tangent directions and sphere-projected candidates, before clipping."""
    # TODO
    raise NotImplementedError


class BoundaryOrthogonal:
    """Bounded decision-based search with queries counted per sample."""

    def __init__(
        self, predictor: Predictor, *, max_queries: int = 1000,
        batch_size: int = 8, max_forward_trials: int = 8,
    ) -> None:
        self.predictor = predictor
        self.max_queries = max_queries
        self.batch_size = batch_size
        self.max_forward_trials = max_forward_trials
        self.queries = 0

    def _predict_labels(self, batch: torch.Tensor) -> torch.Tensor:
        """Provided query counter."""
        if self.queries + len(batch) > self.max_queries:
            raise RuntimeError("Query budget exceeded")
        self.queries += len(batch)
        return predict_labels(self.predictor, batch)

    def _step_toward_source(
        self, source: torch.Tensor, current: torch.Tensor, label: int,
        original_label: int, target: int | None, epsilon: float,
    ) -> tuple[torch.Tensor, int, float]:
        """Try inward steps; increase epsilon after success, halve after rejection."""
        # TODO
        raise NotImplementedError

    def attack(
        self, source: torch.Tensor, initial: torch.Tensor, *,
        max_iterations: int = 40, delta: float = 0.1, epsilon: float = 0.1,
        tolerance: float = 1e-3, seed: int = 42, target: int | None = None,
    ) -> AttackResult:
        """Search from an already-adversarial initialization."""
        # TODO
        raise NotImplementedError
