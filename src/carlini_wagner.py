"""Exercise 3: simplified Carlini-Wagner L2 attack."""

import torch
from torch import nn


class CarliniWagner:
    """Optimize an unconstrained input variable, not model parameters."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @staticmethod
    def _to_image(w: torch.Tensor) -> torch.Tensor:
        """Map an unconstrained tensor to the valid pixel interval."""
        # TODO
        raise NotImplementedError

    @staticmethod
    def _classification_term(
        logits: torch.Tensor, labels: torch.Tensor, kappa: float,
        *, targeted: bool = False,
    ) -> torch.Tensor:
        """Return one margin loss per sample; logits shape [B,K]."""
        # TODO
        raise NotImplementedError

    def perturb_img(
        self, x: torch.Tensor, labels: torch.Tensor, *, c: float = 10.0,
        kappa: float = 0.0, steps: int = 100, lr: float = 0.05,
        targeted: bool = False,
    ) -> torch.Tensor:
        """Return best successful L2 example per sample, or original on failure.

        This teaching version uses a fixed c rather than a binary search.
        A success must meet the chosen class criterion and the kappa margin.
        """
        # TODO
        raise NotImplementedError
