"""Geometric distortion of a handwriting line (BGR uint8 in, BGR uint8 out).

Applied online to the raw line before it is folded into the model's square,
so every epoch sees the same line written a little differently: thicker or
thinner strokes, a different slant and width, and an elastic wobble of the
strokes. Language does not change under any of these, the writer's habits do.
"""

from __future__ import annotations

import cv2
import numpy as np


def stroke_width(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Thicken (erode: dark ink grows) or thin (dilate) the strokes by ~1 px."""
    k = np.ones((2, 2) if rng.random() < 0.6 else (3, 3), np.uint8)
    return cv2.erode(img, k) if rng.random() < 0.5 else cv2.dilate(img, k)


def shear_scale(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random slant (shear +-0.35) and horizontal stretch (0.8-1.2), canvas grown to fit."""
    h, w = img.shape[:2]
    sh, sx = rng.uniform(-0.35, 0.35), rng.uniform(0.8, 1.2)
    out_w = max(8, int(w * sx + abs(sh) * h))
    m = np.float32([[sx, sh, max(0.0, -sh) * h], [0, 1, 0]])
    return cv2.warpAffine(
        img, m, (out_w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def elastic(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Smooth random displacement of a few percent of the line height."""
    h, w = img.shape[:2]
    alpha, sigma = h * rng.uniform(0.02, 0.06), h * rng.uniform(0.15, 0.3)
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    dx *= alpha / (np.abs(dx).max() + 1e-6)
    dy *= alpha / (np.abs(dy).max() + 1e-6)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def distort_line(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.4:
        img = stroke_width(img, rng)
    if rng.random() < 0.7:
        img = shear_scale(img, rng)
    if rng.random() < 0.5:
        img = elastic(img, rng)
    return img
