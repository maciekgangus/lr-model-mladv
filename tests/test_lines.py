"""Tests for the line cleaning of lr_model.data.lines (numpy + OpenCV only)."""

import numpy as np

from lr_model.data.lines import LINE_HEIGHT, clean_crop, fill_mask, page_line_boxes


def _line_on_paper(fill: int | None = None) -> np.ndarray:
    """A grey paper strip with three dark 'words'; optionally framed by a constant fill."""
    img = np.full((80, 400, 3), 200, np.uint8)
    for x0 in (40, 150, 260):
        img[30:50, x0 : x0 + 80] = 30
    if fill is not None:
        img[:10] = fill
        img[:, :20] = fill
    return img


def test_polygon_fill_is_found_and_painted_over():
    img = _line_on_paper(fill=0)
    assert fill_mask(img)[:10].all()
    out = clean_crop(img)
    assert out is not None and out.shape[0] == LINE_HEIGHT
    assert out.min() > 0 or (out == 0).mean() < 0.01  # the black frame does not survive


def test_black_polygon_fill_on_white_paper_is_removed():
    """Regression test for catmus_modern_hw: white scan (>60%) + black polygon corners."""
    img = np.full((80, 400, 3), 250, np.uint8)
    for x0 in (40, 150, 260):
        img[30:50, x0 : x0 + 80] = 60
    img[:12, :120] = 0  # black polygon triangle touching top-left border
    mask = fill_mask(img)
    assert mask[:12, :120].all()
    assert not mask[40, 20]  # white paper is NOT masked
    out = clean_crop(img)
    assert out is not None and (out <= 20).mean() < 0.01


def test_crop_is_trimmed_to_the_ink():
    out = clean_crop(_line_on_paper())
    h, w = out.shape[:2]
    # the ink spans 280 x 20 px (aspect 14) inside a 400 x 80 strip (aspect 5): a crop
    # trimmed to the ink, plus its small margin, keeps an aspect close to the ink's
    assert h == LINE_HEIGHT and 10 < w / h < 15


def test_blank_image_is_rejected():
    assert clean_crop(np.full((60, 300, 3), 220, np.uint8)) is None


def test_page_boxes_drop_cells_and_merged_blocks():
    line = [[0, 100], [600, 100], [600, 130], [0, 130]]  # 600 x 30: a line
    cell = [[0, 200], [40, 200], [40, 230], [0, 230]]  # 40 x 30: a table cell
    block = [[0, 300], [600, 300], [600, 400], [0, 400]]  # 600 x 100: lines merged into a block
    boxes = page_line_boxes([line, line, cell, block])
    assert boxes == [(0, 100, 600, 130), (0, 100, 600, 130)]
