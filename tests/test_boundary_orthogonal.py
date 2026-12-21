import torch

from src.boundary_orthogonal import BoundaryOrthogonal, orthogonal_proposals


def test_orthogonality_and_sphere():
    source = torch.tensor([0.8, 0.7, 0.6])
    current = torch.tensor([0.2, 0.4, 0.3])
    radial = current - source
    directions, candidates = orthogonal_proposals(
        source, current, 0.2, 8, torch.Generator().manual_seed(7)
    )
    assert directions.shape == candidates.shape == (8, 3)
    assert torch.allclose(directions @ radial, torch.zeros(8), atol=1e-6)
    assert torch.allclose(directions.norm(dim=1), (0.2 * radial.norm()).expand(8))
    assert torch.allclose((candidates - source).norm(dim=1), radial.norm().expand(8))


def test_inward_step(model, images):
    attack = BoundaryOrthogonal(model, max_queries=10)
    x = images[0]
    current = torch.full_like(x, 0.2)
    result, label, epsilon = attack._step_toward_source(x, current, 1, 0, None, 0.1)
    assert label == 1 and epsilon > 0.1
    assert (result - x).norm() < (current - x).norm()
    assert attack.queries == 1


def test_attack(model, images):
    x = images[0]
    initial = torch.full_like(x, 0.2)
    attack = BoundaryOrthogonal(model, max_queries=80, batch_size=4)
    result = attack.attack(x, initial, target=1)
    assert result.adversarial_label == 1
    assert model(result.adversarial[None]).argmax(1).item() == 1
    assert result.l2_distance < (initial - x).norm().item()
    assert result.queries <= 80
    assert result.iterations <= 40


def test_query_budget(model, images):
    x = images[0]
    attack = BoundaryOrthogonal(model, max_queries=3, batch_size=8)
    result = attack.attack(x, torch.full_like(x, 0.2))
    assert result.queries == 3
