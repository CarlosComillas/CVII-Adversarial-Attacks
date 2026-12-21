"""Exercise 4: simplified Boundary Attack, inspired by Final 2024."""

import torch

from src.common import Predictor, distance, is_adversarial, predict_labels


class BoundarySimple:
    """Single-image decision-based search, using only predicted labels."""

    def __init__(self, predictor: Predictor) -> None:
        self.predictor = predictor

    def _initialize_perturbed_img(
        self, x: torch.Tensor, original_label: int, *, max_trials: int = 1000,
        target: int | None = None,
    ) -> torch.Tensor:
        """Sample U(0,1) until an adversarial image is found or raise RuntimeError."""
        # ---------------------------
        if target == original_label:
            raise ValueError("Target must differ from the original class")
        for _ in range(max_trials):
            candidate = torch.rand_like(x)
            label = int(predict_labels(self.predictor, candidate[None])[0].item())
            if is_adversarial(label, original_label, target):
                return candidate
        raise RuntimeError("No adversarial initialization found")
        # ---------------------------

    @staticmethod
    def _sample_eta(x: torch.Tensor, eta_scale: float) -> torch.Tensor:
        """Draw Gaussian noise with L2 norm eta_scale."""
        # ---------------------------
        eta = torch.randn_like(x)
        return eta_scale * eta / eta.norm().clamp_min(1e-12)
        # ---------------------------

    @staticmethod
    def _project_onto_boundary(
        original: torch.Tensor, candidate: torch.Tensor, alpha: float
    ) -> torch.Tensor:
        """Interpolate toward original and clamp to [0, 1]."""
        # ---------------------------
        return ((1 - alpha) * candidate + alpha * original).clamp(0, 1)
        # ---------------------------

    def fit(
        self, x: torch.Tensor, epochs: int, *, eta_scale: float = 0.1,
        eta_factor: float = 0.99, alpha: float = 0.1,
        initial: torch.Tensor | None = None, target: int | None = None,
    ) -> torch.Tensor:
        """Keep valid candidates that improve the distance to the source."""
        # ---------------------------
        original = x.detach()
        original_label = int(predict_labels(self.predictor, original[None])[0].item())
        if target == original_label:
            raise ValueError("Target must differ from the original class")
        if initial is None:
            current = self._initialize_perturbed_img(original, original_label, target=target)
        else:
            current = initial.detach().clone()
            from src.common import check_initial

            label = int(predict_labels(self.predictor, current[None])[0].item())
            check_initial(original, current, original_label, label, target)

        for _ in range(epochs):
            eta = self._sample_eta(current, eta_scale)
            candidate = self._project_onto_boundary(original, current + eta, alpha)
            label = int(predict_labels(self.predictor, candidate[None])[0].item())
            if is_adversarial(label, original_label, target):
                if distance(original, candidate) < distance(original, current):
                    current = candidate
            eta_scale *= eta_factor

        return current.detach()
        # ---------------------------
