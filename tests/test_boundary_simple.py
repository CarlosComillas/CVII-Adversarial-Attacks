import torch

from src.boundary_simple import BoundarySimple


def test_initialization_and_noise(model, images):
    torch.manual_seed(7)
    attack = BoundarySimple(model)
    x = images[0]
    initial = attack._initialize_perturbed_img(x, 0)
    assert model(initial[None]).argmax(1).item() == 1
    assert torch.all((initial >= 0) & (initial <= 1))
    eta = attack._sample_eta(x, 0.2)
    assert torch.isclose(eta.norm(), torch.tensor(0.2))


def test_projection(model, images):
    attack = BoundarySimple(model)
    x = images[0]
    candidate = torch.full_like(x, 0.2)
    result = attack._project_onto_boundary(x, candidate, 0.25)
    assert torch.allclose(result, torch.full_like(x, 0.35))


def test_fit(model, images):
    torch.manual_seed(7)
    attack = BoundarySimple(model)
    x = images[0]
    initial = torch.full_like(x, 0.2)
    result = attack.fit(x, 30, eta_scale=0.01, alpha=0.1, initial=initial)
    assert model(result[None]).argmax(1).item() == 1
    assert (result - x).norm() < (initial - x).norm()
