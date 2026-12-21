import torch

from src.pgd import PGD


def test_projection_and_start(model, images):
    attack = PGD(model)
    projected = attack._project(images, images - 10, 0.1)
    assert torch.allclose(projected, images - 0.1)
    assert torch.all(attack._initialize(images, 0.1, False) == images)
    random_start = attack._initialize(images, 0.3, True)
    assert (random_start - images).abs().max() <= 0.300001
    assert torch.all((random_start >= 0) & (random_start <= 1))


def test_pgd(model, images, labels):
    result = PGD(model).perturb_img(
        images, labels, 0.4, 0.1, 5, random_start=False
    )
    assert torch.allclose(result, torch.full_like(images, 0.4), atol=1e-6)
    assert torch.all(model(result).argmax(1) != labels)
    assert (result - images).abs().max() <= 0.400001
    assert not result.requires_grad
    assert model.scale.grad is None


def test_targeted_pgd(model, images):
    target = torch.ones(len(images), dtype=torch.long)
    result = PGD(model).perturb_img(
        images, target, 0.4, 0.1, 5, targeted=True, random_start=False
    )
    assert torch.equal(model(result).argmax(1), target)
