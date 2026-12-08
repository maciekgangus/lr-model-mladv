"""Tests for the line reader and its input (torch on CPU)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lr_model.data.preprocess import line_canvas  # noqa: E402
from lr_model.models.line_cnn import LineCNN  # noqa: E402


def test_line_cnn_gives_one_vector_per_line_of_any_width():
    net = LineCNN(width=32).eval()
    for w in (64, 768):
        assert net(torch.rand(2, 3, 48, w)).shape == (2, 32)


def test_line_canvas_crops_long_lines_and_pads_short_ones():
    long_line = np.zeros((96, 3000, 3), np.uint8)
    short_word = np.full((96, 100, 3), 200, np.uint8)
    assert line_canvas(long_line, 48, 768).shape == (48, 768, 3)
    out = line_canvas(short_word, 48, 768, np.random.default_rng(0))
    assert out.shape == (48, 768, 3)
    assert (out == 200).all()  # padded with the line's own colour, no hard edge
