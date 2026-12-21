"""Tests for the ProtoNet loss and the prototype moving average (lr_model.models.metric)."""

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from lr_model.models.metric import ema_prototypes, protonet_loss  # noqa: E402


def _blocks(separable: bool, p=4, k=6, dim=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    centres = torch.eye(p, dim) if separable else torch.zeros(p, dim)
    z = centres.repeat_interleave(k, 0) + 0.05 * torch.randn(p * k, dim, generator=g)
    return F.normalize(z, dim=1), torch.arange(p).repeat_interleave(k)


def test_protonet_loss_is_low_when_languages_separate():
    z, _ = _blocks(separable=True)
    zn, _ = _blocks(separable=False)
    assert protonet_loss(z, 6) < 0.1 < protonet_loss(zn, 6)


def test_protonet_loss_has_gradients():
    z, _ = _blocks(separable=False)
    z.requires_grad_(True)
    protonet_loss(z, 6).backward()
    assert z.grad is not None and z.grad.abs().sum() > 0


def test_ema_moves_prototypes_to_the_class_means():
    z, y = _blocks(separable=True)
    protos = torch.nn.Parameter(torch.randn(10, 16) * 0.01)
    for _ in range(500):
        ema_prototypes(protos, z, y, 6, momentum=0.9)
    cos = F.normalize(protos[:4], dim=1) @ torch.eye(4, 16).t()
    assert torch.diagonal(cos).min() > 0.95
    assert protos.grad is None  # updated in place, not through the optimiser


def test_cross_source_episodes_split_support_and_queries_by_source():
    from lr_model.train.train_metric import LangSourceBatchSampler

    rows = [
        {"language": lang, "source": f"{lang}_{s}"}
        for lang, n_src in (("aa", 3), ("bb", 2), ("cc", 1))
        for s in range(n_src)
        for _ in range(10)
    ]
    label_of = {"aa": 0, "bb": 1, "cc": 2}
    k = 6
    for batch in LangSourceBatchSampler(rows, label_of, 3, k, 20, seed=0, split_sources=True):
        assert len(batch) == 3 * k
        for b in range(3):
            block = [rows[i] for i in batch[b * k : (b + 1) * k]]
            assert len({r["language"] for r in block}) == 1
            sup = {r["source"] for r in block[: k // 2]}
            qry = {r["source"] for r in block[k // 2 :]}
            assert len(sup) == 1  # one source builds the prototype
            if block[0]["language"] != "cc":
                assert not sup & qry  # and the queries come from the others
