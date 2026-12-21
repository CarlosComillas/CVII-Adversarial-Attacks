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
        # TODO
        raise NotImplementedError

    @staticmethod
    def _sample_eta(x: torch.Tensor, eta_scale: float) -> torch.Tensor:
        """Draw Gaussian noise with L2 norm eta_scale."""
        # TODO
        raise NotImplementedError

    @staticmethod
    def _project_onto_boundary(
        original: torch.Tensor, candidate: torch.Tensor, alpha: float
    ) -> torch.Tensor:
        """Interpolate toward original and clamp to [0, 1]."""
        # TODO
        raise NotImplementedError

    def fit(
        self, x: torch.Tensor, epochs: int, *, eta_scale: float = 0.1,
        eta_factor: float = 0.99, alpha: float = 0.1,
        initial: torch.Tensor | None = None, target: int | None = None,
    ) -> torch.Tensor:
        """Keep valid candidates that improve the distance to the source."""
        # TODO
        raise NotImplementedError
