import torch

from src.fgsm import FGSM


def test_get_perturbations(model, images, labels):
    attack = FGSM(model)
    perturbation = attack._get_perturbations(images, labels, 0.4)
    assert perturbation.shape == images.shape
    assert torch.allclose(perturbation, torch.full_like(images, -0.4))
    assert model.scale.grad is None


def test_perturb_img(model, images, labels):
    attack = FGSM(model)
    before = images.clone()
    result = attack.perturb_img(images, labels, 0.4)
    assert torch.equal(images, before)
    assert not result.requires_grad
    assert torch.all((result >= 0) & (result <= 1))
    assert (result - images).abs().max() <= 0.400001
    assert torch.all(model(result).argmax(1) == 1)


def test_targeted_fgsm(model, images):
    target = torch.ones(len(images), dtype=torch.long)
    result = FGSM(model).perturb_img(images, target, 0.4, targeted=True)
    assert torch.equal(model(result).argmax(1), target)
