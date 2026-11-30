"""Image preprocessing shared by training, evaluation, the cache and the API.

One function decides what the model sees, so train/eval/serve can never drift:

1. load the row image (BGR); for word-level rows (``boxes`` set) crop the
   quad's bounding box (+ margin) instead of feeding the whole page,
2. *fold* extreme aspect ratios: a 20:1 handwriting line is cut into k
   chunks stacked vertically (k ~ sqrt(aspect)) so the text keeps its
   resolution instead of being squashed to a few pixels,
3. letterbox to ``size`` x ``size`` (aspect preserved, padded with the image's
   median colour).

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


def preprocess_bgr(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """BGR image of any size -> model-ready RGB uint8 ``size`` x ``size``."""
    return cv2.cvtColor(fold_letterbox(img_bgr, size), cv2.COLOR_BGR2RGB)


def preprocess_row(row: dict, root: str | Path, size: int) -> np.ndarray | None:
    """Manifest row -> model-ready RGB uint8 ``size`` x ``size`` (None if unreadable)."""
    img = load_row_image(row, root)
    return None if img is None else preprocess_bgr(img, size)
