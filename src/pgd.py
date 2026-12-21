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
        # ---------------------------
        delta = (candidate - original).clamp(-epsilon, epsilon)
        return (original + delta).clamp(0, 1)
        # ---------------------------

    def _initialize(
        self, x: torch.Tensor, epsilon: float, random_start: bool
    ) -> torch.Tensor:
        """Start randomly in the feasible set, or at the original batch."""
        # ---------------------------
        if not random_start:
            return x.detach().clone()
        noise = torch.empty_like(x).uniform_(-epsilon, epsilon)
        return self._project(x, x + noise, epsilon).detach()
        # ---------------------------

    def perturb_img(
        self, x: torch.Tensor, labels: torch.Tensor, epsilon: float,
        alpha: float, steps: int, *, targeted: bool = False,
        random_start: bool = True,
    ) -> torch.Tensor:
        """Run PGD, keeping every update within epsilon of the original."""
        # ---------------------------
        original = x.detach()
        adversarial = self._initialize(original, epsilon, random_start)
        direction = -1 if targeted else 1

        for _ in range(steps):
            adversarial = adversarial.detach().requires_grad_(True)
            with torch.enable_grad():
                logits = self.model(adversarial)
                loss = self.criterion(logits, labels)
                gradient = torch.autograd.grad(loss, adversarial)[0]
            candidate = adversarial + direction * alpha * gradient.sign()
            adversarial = self._project(original, candidate, epsilon).detach()

        return adversarial
        # ---------------------------
