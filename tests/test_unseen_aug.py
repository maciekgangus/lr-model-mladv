from pathlib import Path

import numpy as np

from lr_model.eval.unseen_aug import OPS, unseen_augment

SRC = Path(__file__).resolve().parents[1] / "src" / "lr_model"


def test_training_never_imports_unseen_aug():
    for pkg in ("train", "data", "augment", "models"):
        for f in (SRC / pkg).rglob("*.py"):
            assert "unseen_aug" not in f.read_text(encoding="utf-8"), f


def test_ops_keep_shape_and_dtype():
    rng = np.random.default_rng(0)
    img = np.full((48, 768, 3), 230, np.uint8)
    img[15:35, 50:700] = 40
    for op in OPS:
        out = op(img.copy(), rng)
        assert out.shape == img.shape and out.dtype == np.uint8, op.__name__
    out, names = unseen_augment(img, np.random.default_rng(1))
    assert out.shape == img.shape and len(set(names)) == 2
