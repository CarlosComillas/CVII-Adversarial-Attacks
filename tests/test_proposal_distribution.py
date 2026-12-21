import pytest
import torch

from src.proposal_distribution import ProposalDistributionAttack


def fixed_proposal(amount):
    def proposal(current, generator):
        return torch.full_like(current, amount)
    return proposal


def test_accept_improvement(model, images):
    x = images[0]
    initial = torch.full_like(x, 0.2)
    attack = ProposalDistributionAttack(model, fixed_proposal(0.1))
    result = attack.attack(x, initial, max_iterations=1, max_queries=3, target=1)
    assert torch.allclose(result.adversarial, torch.full_like(x, 0.3))
    assert result.queries == 3 and result.iterations == 1


@pytest.mark.parametrize("amount", [0.6, -0.1])
def test_reject_bad_proposal(model, images, amount):
    x = images[0]
    initial = torch.full_like(x, 0.2)
    attack = ProposalDistributionAttack(model, fixed_proposal(amount))
    result = attack.attack(x, initial, max_iterations=1)
    assert torch.equal(result.adversarial, initial)


def test_out_of_bounds_not_queried(model, images):
    x = images[0]
    initial = torch.full_like(x, 0.2)
    attack = ProposalDistributionAttack(model, fixed_proposal(-1.0))
    result = attack.attack(x, initial, max_iterations=5)
    assert result.queries == 2 and result.iterations == 5


def test_optional_improvement(model, images):
    x = images[0]
    initial = torch.full_like(x, 0.2)
    attack = ProposalDistributionAttack(model, fixed_proposal(-0.1))
    result = attack.attack(x, initial, max_iterations=1, require_improvement=False)
    assert torch.allclose(result.adversarial, torch.full_like(x, 0.1))


def test_invalid_initialization(model, images):
    attack = ProposalDistributionAttack(model, fixed_proposal(0.1))
    with pytest.raises(ValueError):
        attack.attack(images[0], images[0])
