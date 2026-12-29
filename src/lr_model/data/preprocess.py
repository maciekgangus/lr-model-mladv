"""Image preprocessing shared by training, evaluation, the cache and the API.

One function decides what the model sees, so train/eval/serve can never drift:

1. load the row image (BGR); for word-level rows (``boxes`` set) crop the
   quad's bounding box (+ margin) instead of feeding the whole page,
2. *fold* extreme aspect ratios: a 20:1 handwriting line is cut into k
   chunks stacked vertically (k ~ sqrt(aspect)) so the text keeps its
   resolution instead of being squashed to a few pixels,
3. letterbox to ``size`` x ``size`` (aspect preserved, padded with the image's
   median colour).

``page_mode="block"`` (config ``data.page_mode``) adds a step before 2: a
full-page image is replaced by its most ink-dense text block
(:func:`ink_block`). A whole page shrunk to 384 px shows mostly layout, paper
and scanner - per-source cues the classifier latches onto - while a block
keeps the handwriting at ~3-4x the resolution. Deterministic, so train, eval
and the API see the same crop.

Returns RGB uint8 HxWx3. Normalisation happens inside the model
(:class:`lr_model.models.build.Normalized`).
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(0)  # dataloader workers parallelise; avoid thread oversubscription

FOLD_ASPECT = 2.0  # fold when w/h (or h/w) exceeds this
MAX_FOLDS = 8
BOX_MARGIN = 0.15  # relative margin around a word quad crop
PAGE_MODES = ("full", "block")
PAGE_MIN_SIDE = 1000  # "page": longest side >= this ...
PAGE_MAX_ASPECT = 2.0  # ... and not a wide line image (w/h below this)
BLOCK_W, BLOCK_ASPECT = 0.8, 2.0  # block = 80 % of the page width, 2:1


def is_page(img: np.ndarray) -> bool:
    """True for full-page images (large and not line-shaped)."""
    h, w = img.shape[:2]
    return max(h, w) >= PAGE_MIN_SIDE and w / max(h, 1) < PAGE_MAX_ASPECT


def ink_block(img: np.ndarray) -> np.ndarray:
    """Crop of ``img`` (BGR page) covering its densest ink region.

    The window is ``BLOCK_W`` of the width with a ``BLOCK_ASPECT`` : 1 shape;
    its position maximises the ink pixel count on a 256 px proxy (integral
    image). Falls back to the centre when the page has (almost) no ink.
    """
    h, w = img.shape[:2]
    bw, bh = int(w * BLOCK_W), min(h, int(w * BLOCK_W / BLOCK_ASPECT))
    k = 256 / max(h, w)
    sh, sw = max(1, round(h * k)), max(1, round(w * k))
    g = cv2.cvtColor(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.int16)
    ink = (np.abs(g - np.median(g)) > 25).astype(np.float64)
    wh, ww = max(1, round(bh * k)), max(1, round(bw * k))
    integ = np.pad(ink.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = integ[wh:, ww:] - integ[:-wh, ww:] - integ[wh:, :-ww] + integ[:-wh, :-ww]
    if sums.size == 0 or sums.max() < 0.01 * wh * ww:
        y0, x0 = (h - bh) // 2, (w - bw) // 2
    else:
        yy, xx = np.unravel_index(int(np.argmax(sums)), sums.shape)
        y0 = min(int(yy / k), h - bh)
        x0 = min(int(xx / k), w - bw)
    return img[y0 : y0 + bh, x0 : x0 + bw]


def crop_quads(img: np.ndarray, quads: list, margin: float = BOX_MARGIN) -> np.ndarray:
    """Crop the axis-aligned bounding box of ``quads`` (+ relative margin)."""
    pts = np.asarray(quads, dtype=np.float32).reshape(-1, 2)
    if pts.size == 0:
        return img
    h, w = img.shape[:2]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    mx = (x1 - x0) * margin + 2
    my = (y1 - y0) * margin + 2
    x0, x1 = int(max(0, math.floor(x0 - mx))), int(min(w, math.ceil(x1 + mx)))
    y0, y1 = int(max(0, math.floor(y0 - my))), int(min(h, math.ceil(y1 + my)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return img
    return img[y0:y1, x0:x1]


def _fold(img: np.ndarray, axis: int) -> np.ndarray:
    """Cut along ``axis`` (1 = width) into k chunks and stack them the other way."""
    h, w = img.shape[:2]
    long_, short = (w, h) if axis == 1 else (h, w)
    k = int(min(MAX_FOLDS, max(1, round(math.sqrt(long_ / max(short, 1))))))
    if k <= 1:
        return img
    step = math.ceil(long_ / k)
    fill = np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)
    gap = max(2, short // 8)
    chunks = []
    for i in range(k):
        c = img[:, i * step : (i + 1) * step] if axis == 1 else img[i * step : (i + 1) * step]
        if (c.shape[1] if axis == 1 else c.shape[0]) < step:  # pad the last chunk
            pad_shape = (h, step - c.shape[1], 3) if axis == 1 else (step - c.shape[0], w, 3)
            c = np.concatenate([c, np.full(pad_shape, fill, np.uint8)], axis=axis)
        chunks.append(c)
        if i < k - 1:
            gshape = (gap, step, 3) if axis == 1 else (step, gap, 3)
            chunks.append(np.full(gshape, fill, np.uint8))
    return np.concatenate(chunks, axis=0 if axis == 1 else 1)


def fold_letterbox(img: np.ndarray, size: int) -> np.ndarray:
    """Fold extreme aspect ratios, then letterbox to ``size`` x ``size``."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if w / max(h, 1) > FOLD_ASPECT:
        img = _fold(img, axis=1)
    elif h / max(w, 1) > FOLD_ASPECT:
        img = _fold(img, axis=0)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    fill = np.median(resized.reshape(-1, 3), axis=0).astype(np.uint8)
    canvas = np.empty((size, size, 3), np.uint8)
    canvas[:] = fill
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def load_row_image(row: dict, root: str | Path) -> np.ndarray | None:
    """Read the row's image (BGR) and crop its word quad(s) if present."""
    img = cv2.imread(str(Path(root) / row["image"]), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if row.get("boxes"):
        img = crop_quads(img, row["boxes"])
    return img


def preprocess_bgr(img_bgr: np.ndarray, size: int, page_mode: str = "full") -> np.ndarray:
    """BGR image of any size -> model-ready RGB uint8 ``size`` x ``size``."""
    if page_mode not in PAGE_MODES:
        raise ValueError(f"page_mode must be one of {PAGE_MODES}, got {page_mode!r}")
    if page_mode == "block" and is_page(img_bgr):
        img_bgr = ink_block(img_bgr)
    return cv2.cvtColor(fold_letterbox(img_bgr, size), cv2.COLOR_BGR2RGB)


def line_canvas(
    img_bgr: np.ndarray, height: int, width: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """A text line as RGB uint8 ``height`` x ``width``: scaled to ``height``, then a
    ``width`` window of it (random in training, the start otherwise), or padded with
    its median colour (at a random offset in training) when shorter. A column
    (vertical writing, at least 1.5x taller than wide) is turned so that its top
    comes first."""
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    if img_bgr.shape[0] >= 1.5 * img_bgr.shape[1]:
        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w = img_bgr.shape[:2]
    s = height / max(h, 1)
    nw = max(1, round(w * s))
    img = cv2.resize(
        img_bgr, (nw, height), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    )
    if nw >= width:
        x0 = int(rng.integers(0, nw - width + 1)) if rng is not None else 0
        img = img[:, x0 : x0 + width]
    else:
        canvas = np.empty((height, width, 3), np.uint8)
        canvas[:] = np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)
        x0 = int(rng.integers(0, width - nw + 1)) if rng is not None else 0
        canvas[:, x0 : x0 + nw] = img
        img = canvas
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess_row(
    row: dict, root: str | Path, size: int, page_mode: str = "full"
) -> np.ndarray | None:
    """Manifest row -> model-ready RGB uint8 ``size`` x ``size`` (None if unreadable)."""
    img = load_row_image(row, root)
    return None if img is None else preprocess_bgr(img, size, page_mode)
