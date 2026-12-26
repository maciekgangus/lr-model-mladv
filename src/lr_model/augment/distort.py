"""Geometric distortion of a handwriting line (BGR uint8 in, BGR uint8 out).

Applied online to the raw line before it is folded into the model's square,
so every epoch sees the same line written a little differently: thicker or
thinner strokes, a different slant and width, and an elastic wobble of the
strokes, a skewed or wavy baseline, a low-resolution capture, and a line read
upside down. Language does not change under any of these, the writer's habits,
the camera and the orientation do.
"""

from __future__ import annotations

import cv2
import numpy as np


def stroke_width(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Thicken (erode: dark ink grows) the strokes by 1-3 px or thin them by 1 px.

    Thinning is skipped when it would wipe out more than half of the ink, as
    it does on thin pen strokes.
    """
    if rng.random() < 0.6:
        return cv2.erode(img, np.ones((int(rng.choice([2, 2, 3, 4])),) * 2, np.uint8))
    thin = cv2.dilate(img, np.ones((2, 2), np.uint8))
    ink = lambda im: int((cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) < 128).sum())  # noqa: E731
    return thin if ink(thin) >= 0.5 * ink(img) else img


def pen_pressure(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stroke width that swells and thins smoothly along the line, as pen pressure varies."""
    from lr_model.augment.mix import ink_mask

    h, w = img.shape[:2]
    k = np.ones((int(rng.choice([2, 3])),) * 2, np.uint8)
    m = ink_mask(img)
    dark = not m.any() or img[m].mean() <= img[~m].mean()
    thick = cv2.erode(img, k) if dark else cv2.dilate(img, k)
    x = np.arange(w, dtype=np.float32)
    wgt = 0.5 + 0.5 * np.sin(2 * np.pi * x / (h * rng.uniform(3, 12)) + rng.uniform(0, 2 * np.pi))
    wgt = wgt[None, :, None] if img.ndim == 3 else wgt[None, :]
    return (img * (1 - wgt) + thick * wgt).astype(np.uint8)


def shear_scale(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random slant (shear +-0.5) and horizontal stretch (0.65-1.35), canvas grown to fit."""
    h, w = img.shape[:2]
    sh, sx = rng.uniform(-0.5, 0.5), rng.uniform(0.65, 1.35)
    out_w = max(8, int(w * sx + abs(sh) * h))
    m = np.float32([[sx, sh, max(0.0, -sh) * h], [0, 1, 0]])
    return cv2.warpAffine(
        img, m, (out_w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def elastic(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Smooth random displacement of a few percent of the line height."""
    h, w = img.shape[:2]
    alpha, sigma = h * rng.uniform(0.02, 0.09), h * rng.uniform(0.15, 0.3)
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    dx *= alpha / (np.abs(dx).max() + 1e-6)
    dy *= alpha / (np.abs(dy).max() + 1e-6)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def skew(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotate the line by up to +-8 deg, less on long lines, at its own height.

    The canvas only grows in width: a taller canvas shrinks the text when the
    line is scaled back to the model's line height. The angle is capped so the
    ends of the line move by at most 17 % of its height, which keeps them inside
    the margins of a cleaned crop.
    """
    h, w = img.shape[:2]
    a = np.radians(rng.uniform(-1, 1) * min(8.0, np.degrees(np.arcsin(min(1.0, 0.35 * h / w)))))
    nw = int(w * abs(np.cos(a)) + h * abs(np.sin(a)))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), np.degrees(a), 1.0)
    m[0, 2] += (nw - w) / 2
    return cv2.warpAffine(img, m, (nw, h), borderMode=cv2.BORDER_REPLICATE)


def wavy(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Baseline that rises and falls along the line (a sine of 0.05-0.15 line heights).

    Stays at the line's height (see :func:`skew`); the margins of a cleaned crop
    absorb the shift.
    """
    h, w = img.shape[:2]
    amp, period = h * rng.uniform(0.05, 0.15), h * rng.uniform(4, 14)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dy = amp * np.sin(2 * np.pi * gx / period + rng.uniform(0, 2 * np.pi))
    return cv2.remap(img, gx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def low_res(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Downscale to 25-60 % and back, as a distant phone photo or a coarse scan."""
    h, w = img.shape[:2]
    f = rng.uniform(0.25, 0.6)
    small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def upside_down(img: np.ndarray) -> np.ndarray:
    """The line rotated by 180 deg, as a page photographed the wrong way round."""
    return img[::-1, ::-1].copy()


def distort_line(
    img: np.ndarray, rng: np.random.Generator, allow_upside_down: bool = True
) -> np.ndarray:
    if rng.random() < 0.4:
        img = stroke_width(img, rng)
    if rng.random() < 0.25:
        img = pen_pressure(img, rng)
    if rng.random() < 0.7:
        img = shear_scale(img, rng)
    if rng.random() < 0.5:
        img = elastic(img, rng)
    if rng.random() < 0.3:
        img = wavy(img, rng)
    if rng.random() < 0.4:
        img = skew(img, rng)
    if rng.random() < 0.2:
        img = low_res(img, rng)
    if allow_upside_down and rng.random() < 0.1:
        img = upside_down(img)
    return img
