"""Small deterministic classifier for all revision exercises."""

import pytest
import torch
from torch import nn


class ToyClassifier(nn.Module):
    """Class 0 for mean above 0.5; class 1 otherwise."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = self.scale * (x.flatten(1).mean(1) - 0.5)
        return torch.stack((score, -score), dim=1)


@pytest.fixture
def model() -> ToyClassifier:
    return ToyClassifier().eval()


@pytest.fixture
def images() -> torch.Tensor:
    return torch.full((2, 1, 2, 2), 0.8)


@pytest.fixture
def labels() -> torch.Tensor:
    return torch.zeros(2, dtype=torch.long)
