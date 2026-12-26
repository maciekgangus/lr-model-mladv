import math

import pytest

torch = pytest.importorskip("torch")

from lr_model.models.metric import arcface_logits  # noqa: E402


def test_margin_never_rewards_the_target():
    cos = torch.linspace(-1, 1, 201).unsqueeze(1).repeat(1, 3)
    y = torch.zeros(201, dtype=torch.long)
    out = arcface_logits(cos, y, margin=0.2, scale=1.0)
    assert (out[:, 0] <= cos[:, 0] + 1e-6).all()  # the target logit only ever drops
    assert torch.allclose(out[:, 1:], cos[:, 1:])
    # monotone in cos, so pointing away from every prototype never pays
    assert (out[1:, 0] >= out[:-1, 0] - 1e-6).all()
    assert math.isclose(out[-1, 0].item(), math.cos(math.acos(1 - 1e-6) + 0.2), rel_tol=1e-4)
