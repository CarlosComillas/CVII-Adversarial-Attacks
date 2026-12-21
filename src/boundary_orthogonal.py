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
    # ---------------------------
    radial = (current - source).flatten()
    radius = radial.norm()
    if radius.item() == 0:
        raise ValueError("Source and current must differ")
    unit = radial / radius
    noise = torch.randn(
        count, radial.numel(), device=source.device, dtype=source.dtype,
        generator=generator,
    )
    tangent = noise - (noise @ unit)[:, None] * unit
    tangent = tangent / tangent.norm(dim=1, keepdim=True).clamp_min(1e-12)
    tangent = tangent * (delta * radius)
    projected = radial[None] + tangent
    projected = radius * projected / projected.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (
        tangent.reshape(count, *source.shape),
        source[None] + projected.reshape(count, *source.shape),
    )
    # ---------------------------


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
        # ---------------------------
        for _ in range(self.max_forward_trials):
            if self.queries >= self.max_queries:
                break
            candidate = (current + epsilon * (source - current)).clamp(0, 1)
            pred = int(self._predict_labels(candidate[None])[0].item())
            if is_adversarial(pred, original_label, target):
                return candidate, pred, min(1.0, epsilon * 1.5)
            epsilon *= 0.5
        return current, label, epsilon
        # ---------------------------

    def attack(
        self, source: torch.Tensor, initial: torch.Tensor, *,
        max_iterations: int = 40, delta: float = 0.1, epsilon: float = 0.1,
        tolerance: float = 1e-3, seed: int = 42, target: int | None = None,
    ) -> AttackResult:
        """Search from an already-adversarial initialization."""
        # ---------------------------
        self.queries = 0
        source = source.detach()
        current = initial.detach().clone()
        if self.max_queries < 2:
            raise ValueError("At least two initial queries needed")
        labels = self._predict_labels(torch.stack((source, current)))
        original_label, label = (int(value.item()) for value in labels)
        check_initial(source, current, original_label, label, target)
        generator = torch.Generator(device=source.device).manual_seed(seed)
        iterations = 0
        epsilon = min(1.0, epsilon)

        while (
            iterations < max_iterations
            and self.queries < self.max_queries
            and distance(source, current) > tolerance
        ):
            count = min(self.batch_size, self.max_queries - self.queries)
            if count <= 0:
                break
            iterations += 1
            _, proposals = orthogonal_proposals(source, current, delta, count, generator)
            proposals = proposals.clamp(0, 1)
            predictions = self._predict_labels(proposals)
            accepted = [
                i for i in range(count)
                if is_adversarial(int(predictions[i].item()), original_label, target)
            ]
            rate = len(accepted) / count
            if rate > 0.5:
                delta *= 1.5
            elif rate < 0.2:
                delta *= 0.5
            if not accepted:
                continue
            index = min(accepted, key=lambda i: distance(source, proposals[i]))
            if distance(source, proposals[index]) <= distance(source, current) + 1e-6:
                current = proposals[index]
                label = int(predictions[index].item())
            current, label, epsilon = self._step_toward_source(
                source, current, label, original_label, target, epsilon
            )

        return AttackResult(
            current, original_label, label, self.queries, iterations,
            distance(source, current),
        )
        # ---------------------------
