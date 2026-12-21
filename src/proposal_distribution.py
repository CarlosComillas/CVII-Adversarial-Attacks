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
        # ---------------------------
        source = source.detach()
        current = initial.detach().clone()
        if max_queries < 2:
            raise ValueError("At least two initial queries needed")
        labels = predict_labels(self.predictor, torch.stack((source, current)))
        original_label, label = (int(value.item()) for value in labels)
        check_initial(source, current, original_label, label, target)
        queries = 2
        iterations = 0
        current_dist = distance(source, current)
        generator = torch.Generator(device=source.device).manual_seed(seed)

        while (
            iterations < max_iterations and queries < max_queries
            and current_dist > tolerance
        ):
            iterations += 1
            eta = self.proposal(current, generator)
            candidate = current + eta
            if not in_bounds(candidate):
                continue
            prediction = int(predict_labels(self.predictor, candidate[None])[0].item())
            queries += 1
            if not is_adversarial(prediction, original_label, target):
                continue
            candidate_dist = distance(source, candidate)
            if require_improvement and candidate_dist >= current_dist:
                continue
            current = candidate
            label = prediction
            current_dist = candidate_dist

        return AttackResult(current, original_label, label, queries, iterations, current_dist)
        # ---------------------------
