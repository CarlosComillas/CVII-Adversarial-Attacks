import torch

from src.carlini_wagner import CarliniWagner


def test_to_image_and_margin():
    w = torch.tensor([-5.0, 0.0, 5.0])
    image = CarliniWagner._to_image(w)
    assert torch.all((image >= 0) & (image <= 1))
    assert image[1] == 0.5
    logits = torch.tensor([[4.0, 2.0, 1.0], [1.0, 3.0, 4.0]])
    labels = torch.tensor([0, 1])
    margin = CarliniWagner._classification_term(logits, labels, 0.5)
    assert torch.allclose(margin, torch.tensor([2.0, -0.5]))
    targeted = CarliniWagner._classification_term(
        logits, labels, 0.5, targeted=True
    )
    assert torch.allclose(targeted, torch.tensor([-0.5, 1.0]))


def test_cw(model, images, labels):
    result = CarliniWagner(model).perturb_img(images, labels, steps=100)
    assert torch.all((result >= 0) & (result <= 1))
    assert torch.all(model(result).argmax(1) != labels)
    assert not result.requires_grad
    assert model.scale.grad is None


def test_cw_targeted(model, images):
    target = torch.ones(len(images), dtype=torch.long)
    result = CarliniWagner(model).perturb_img(
        images, target, targeted=True, steps=100
    )
    assert torch.equal(model(result).argmax(1), target)


def test_cw_returns_original_on_failure(model, images, labels):
    result = CarliniWagner(model).perturb_img(images, labels, steps=0)
    assert torch.equal(result, images)
