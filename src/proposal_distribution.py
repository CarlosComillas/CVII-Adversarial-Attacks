"""Exercise 6: general proposal-distribution attack."""

from collections.abc import Callable

import torch

from src.common import (
    AttackResult, Predictor, check_initial, distance, in_bounds, is_adversarial,
    predict_labels,
)

Proposal = Callable[[torch.Tensor, torch.Generator], torch.Tensor]


class ProposalDistributionAttack:
    """Accept or reject candidates from a supplied perturbation sampler."""

    def __init__(self, predictor: Predictor, proposal: Proposal) -> None:
        self.predictor = predictor
        self.proposal = proposal

    def attack(
        self, source: torch.Tensor, initial: torch.Tensor, *,
        max_iterations: int = 100, max_queries: int = 1000,
        tolerance: float = 1e-3, seed: int = 42, target: int | None = None,
        require_improvement: bool = True,
    ) -> AttackResult:
        """Use callback eta, count queries and return the final valid candidate."""
        # TODO
        raise NotImplementedError
