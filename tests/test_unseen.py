"""Tests for lr_model.eval.unseen few-shot probing (numpy only)."""

import numpy as np

from lr_model.eval.unseen import few_shot, split_support


def _rows_and_emb(separable: bool):
    rng = np.random.default_rng(0)
    rows, emb = [], []
    centres = np.eye(3, 8)
    for li, lang in enumerate(["aa", "bb", "cc"]):
        for si in range(2):
            for _ in range(30):
                rows.append({"language": lang, "source": f"{lang}_s{si}"})
                v = (centres[li] if separable else 0) + 0.05 * rng.standard_normal(8)
                emb.append(v / np.linalg.norm(v))
    return rows, np.array(emb)


def test_cross_source_support_and_queries_do_not_share_a_source():
    rng = np.random.default_rng(1)
    idx = {"s0": list(range(10)), "s1": list(range(10, 20))}
    sup, q = split_support(idx, 5, xsrc=True, rng=rng)
    assert len(sup) == 5 and q
    src_of = lambda i: "s0" if i < 10 else "s1"  # noqa: E731
    assert len({src_of(i) for i in sup}) == 1
    assert src_of(sup[0]) not in {src_of(i) for i in q}


def test_few_shot_separable_is_perfect_and_noise_is_near_chance():
    rng = np.random.default_rng(2)
    rows, emb = _rows_and_emb(separable=True)
    assert few_shot(emb, rows, ["aa", "bb", "cc"], 5, True, 20, rng)["acc"] == 1.0
    rows, emb = _rows_and_emb(separable=False)
    assert few_shot(emb, rows, ["aa", "bb", "cc"], 5, True, 50, rng)["acc"] < 0.6
