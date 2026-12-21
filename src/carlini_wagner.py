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
        # ---------------------------
        return (w.tanh() + 1) / 2
        # ---------------------------

    @staticmethod
    def _classification_term(
        logits: torch.Tensor, labels: torch.Tensor, kappa: float,
        *, targeted: bool = False,
    ) -> torch.Tensor:
        """Return one margin loss per sample; logits shape [B,K]."""
        # ---------------------------
        selected = logits.gather(1, labels[:, None]).squeeze(1)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask.scatter_(1, labels[:, None], True)
        other = logits.masked_fill(mask, -torch.inf).max(dim=1).values
        margin = other - selected if targeted else selected - other
        return margin.clamp_min(-kappa)
        # ---------------------------

    def perturb_img(
        self, x: torch.Tensor, labels: torch.Tensor, *, c: float = 10.0,
        kappa: float = 0.0, steps: int = 100, lr: float = 0.05,
        targeted: bool = False,
    ) -> torch.Tensor:
        """Return best successful L2 example per sample, or original on failure.

        This teaching version uses a fixed c rather than a binary search.
        A success must meet the chosen class criterion and the kappa margin.
        """
        # ---------------------------
        original = x.detach()
        w = torch.atanh((2 * original - 1).clamp(-0.999999, 0.999999))
        w = w.detach().requires_grad_(True)
        optimizer = torch.optim.Adam([w], lr=lr)
        best = original.clone()
        best_dist = torch.full((len(x),), torch.inf, device=x.device, dtype=x.dtype)

        with torch.enable_grad():
            for step in range(steps + 1):
                candidate = self._to_image(w)
                logits = self.model(candidate)
                distance = (candidate - original).flatten(1).square().sum(1)
                margin = self._classification_term(
                    logits, labels, kappa, targeted=targeted
                )
                prediction = logits.argmax(dim=1)
                valid = prediction.eq(labels) if targeted else prediction.ne(labels)
                improve = valid & (margin <= -kappa) & (distance < best_dist)

                with torch.no_grad():
                    best[improve] = candidate[improve]
                    best_dist[improve] = distance[improve]

                if step == steps:
                    break
                loss = (distance + c * margin).sum()
                optimizer.zero_grad()
                w.grad = torch.autograd.grad(loss, w)[0]
                optimizer.step()

        return best.detach()
        # ---------------------------
