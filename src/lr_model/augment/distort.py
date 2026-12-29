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


def _is_dark_ink(img: np.ndarray) -> bool:
    """True when strokes are darker than the paper background."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    lo, hi = np.percentile(gray, [15, 85])
    med = float(np.median(gray))
    return (med - lo) >= (hi - med)


def stroke_width(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Thicken or thin strokes proportionally to line height (polarity-aware).

    Scales the morphological kernel with ``h / 48`` so high-resolution archival
    scans get a real stroke-width change after resizing to 48 px height.
    """
    h = img.shape[0]
    scale = max(1.0, h / 48.0)
    dark = _is_dark_ink(img)
    if rng.random() < 0.55:  # thicken ink
        k = max(2, min(6, round(float(rng.choice([2, 2, 3])) * scale)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.erode(img, kernel) if dark else cv2.dilate(img, kernel)
    # thin ink, guarded so thin pen strokes are not wiped out
    k = max(2, min(5, round(float(rng.choice([2, 2, 3])) * scale)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    thin = cv2.dilate(img, kernel) if dark else cv2.erode(img, kernel)
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray1 = cv2.cvtColor(thin, cv2.COLOR_BGR2GRAY) if thin.ndim == 3 else thin
    thr = float(np.percentile(gray0, 15 if dark else 85))
    ink0 = int((gray0 <= thr).sum() if dark else (gray0 >= thr).sum())
    ink1 = int((gray1 <= thr).sum() if dark else (gray1 >= thr).sum())
    return thin if ink1 >= 0.4 * max(ink0, 1) else img


def pen_pressure(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stroke width that swells and thins smoothly along the line, as pen pressure varies."""
    h, w = img.shape[:2]
    scale = max(1.0, h / 48.0)
    k_sz = max(2, min(7, round(float(rng.choice([2, 3])) * scale)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    dark = _is_dark_ink(img)
    thick = cv2.erode(img, k) if dark else cv2.dilate(img, k)
    x = np.arange(w, dtype=np.float32)
    wgt = 0.5 + 0.5 * np.sin(2 * np.pi * x / (h * rng.uniform(3, 12)) + rng.uniform(0, 2 * np.pi))
    wgt = wgt[None, :, None] if img.ndim == 3 else wgt[None, :]
    return (img * (1 - wgt) + thick * wgt).astype(np.uint8)


def shear_scale(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random slant (shear +-0.55) and horizontal stretch (0.60-1.45), canvas grown to fit."""
    h, w = img.shape[:2]
    sh, sx = rng.uniform(-0.55, 0.55), rng.uniform(0.60, 1.45)
    out_w = max(8, int(w * sx + abs(sh) * h))
    m = np.float32([[sx, sh, max(0.0, -sh) * h], [0, 1, 0]])
    return cv2.warpAffine(
        img, m, (out_w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def ink_fade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uneven ink fading / dry-pen dropout along the line (simulates aged iron-gall ink)."""
    h, w = img.shape[:2]
    paper = np.median(img.reshape(-1, img.shape[2]), axis=0) if img.ndim == 3 else np.median(img)
    sh, sw = max(2, h // 12 + 2), max(2, w // 24 + 2)
    field = rng.uniform(0.35, 1.0, (sh, sw)).astype(np.float32)
    field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
    field = np.clip(field, 0.35, 1.0)
    wgt = field[..., None] if img.ndim == 3 else field
    out = img.astype(np.float32) * wgt + np.asarray(paper, np.float32) * (1.0 - wgt)
    return np.clip(out, 0, 255).astype(np.uint8)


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
    if rng.random() < 0.65:
        img = stroke_width(img, rng)
    if rng.random() < 0.35:
        img = pen_pressure(img, rng)
    if rng.random() < 0.80:
        img = shear_scale(img, rng)
    if rng.random() < 0.55:
        img = elastic(img, rng)
    if rng.random() < 0.35:
        img = wavy(img, rng)
    if rng.random() < 0.45:
        img = skew(img, rng)
    if rng.random() < 0.30:
        img = ink_fade(img, rng)
    if rng.random() < 0.25:
        img = low_res(img, rng)
    if allow_upside_down and rng.random() < 0.1:
        img = upside_down(img)
    return img
