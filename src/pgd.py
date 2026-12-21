"""Exercise 2: Projected Gradient Descent (L-infinity)."""

import torch
from torch import nn


class PGD:
    """Iterative attack constrained around the original input."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.criterion = nn.CrossEntropyLoss()

    @staticmethod
    def _project(
        original: torch.Tensor, candidate: torch.Tensor, epsilon: float
    ) -> torch.Tensor:
        """Project into the L-infinity ball and valid pixel range."""
        # TODO
        raise NotImplementedError

    def _initialize(
        self, x: torch.Tensor, epsilon: float, random_start: bool
    ) -> torch.Tensor:
        """Start randomly in the feasible set, or at the original batch."""
        # TODO
        raise NotImplementedError

    def perturb_img(
        self, x: torch.Tensor, labels: torch.Tensor, epsilon: float,
        alpha: float, steps: int, *, targeted: bool = False,
        random_start: bool = True,
    ) -> torch.Tensor:
        """Run PGD, keeping every update within epsilon of the original."""
        # TODO
        raise NotImplementedError
