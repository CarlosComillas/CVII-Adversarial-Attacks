"""Exercise 1: Fast Gradient Sign Method (FGSM)."""

import torch
from torch import nn


class FGSM:
    """Single-step white-box attack on inputs in [0, 1]."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.criterion = nn.CrossEntropyLoss()

    def _get_perturbations(
        self, x: torch.Tensor, labels: torch.Tensor, epsilon: float,
        *, targeted: bool = False,
    ) -> torch.Tensor:
        """Return signed perturbations shaped [B, C, H, W].

        labels are original classes for untargeted and desired classes for
        targeted. Do not accumulate gradients in model parameters.
        """
        # ---------------------------
        x_grad = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            loss = self.criterion(self.model(x_grad), labels)
            gradient = torch.autograd.grad(loss, x_grad)[0]
        direction = -1 if targeted else 1
        return direction * epsilon * gradient.sign()
        # ---------------------------

    def perturb_img(
        self, x: torch.Tensor, labels: torch.Tensor, epsilon: float,
        *, targeted: bool = False,
    ) -> torch.Tensor:
        """Return a detached adversarial batch in [0, 1]."""
        # ---------------------------
        perturbation = self._get_perturbations(
            x, labels, epsilon, targeted=targeted
        )
        return (x + perturbation).clamp(0, 1).detach()
        # ---------------------------
