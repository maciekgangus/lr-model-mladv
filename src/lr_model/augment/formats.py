"""Format-mixing augmentation: break "image format = language" shortcuts.

With (mostly) one source per language, a classifier can identify the
*format* of a source instead of its script: whole page vs. line vs. word
crop vs. isolated glyph, image resolution, polarity. This module derives new
training images from existing ones so every format appears for every language
that can support it:

* ``word``  - a short window (1.5-4x line height) cut from a text line,
* ``glyph`` - a roughly square (~1x height) window cut from a text line,
* ``block`` - a native-resolution window cut from a page (text stays legible
  after the 384-px letterbox, unlike the whole page),
* ``compose`` - a line assembled from 4-10 isolated characters of one
  language (for character-level sources such as he_chars / kmnist),
* optional ``lowres`` - downscale to a 16-40 px text height (resolution jitter).

Pure functions on numpy images (BGR uint8); the CLI driver is
``scripts/run_format_aug.py``.
"""

from __future__ import annotations

import cv2
import numpy as np

LINE_ASPECT = 3.0  # w/h above this -> treated as a text line
PAGE_MIN_SIDE = 900  # max side above this (and not a line) -> treated as a page
CHAR_MAX_SIDE = 160  # max side below this (and near-square) -> isolated character
MIN_INK_FRAC = 0.02  # reject crops with less "ink" than this


def image_kind(img: np.ndarray) -> str:
    """Classify an image as ``line`` / ``page`` / ``char`` / ``other`` by its shape."""
    h, w = img.shape[:2]
    if w / max(h, 1) >= LINE_ASPECT:
        return "line"
    if max(h, w) >= PAGE_MIN_SIDE:
        return "page"
    if max(h, w) <= CHAR_MAX_SIDE and 0.5 <= w / max(h, 1) <= 2.0:
        return "char"
    return "other"


def ink_fraction(img: np.ndarray, thresh: int = 40) -> float:
    """Fraction of pixels that differ from the median grey level by more than ``thresh``."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    med = np.median(g)
    return float((np.abs(g.astype(np.int16) - med) > thresh).mean())


def has_ink(img: np.ndarray) -> bool:
    """True when the crop contains enough foreground to plausibly show text."""
    return img.size > 0 and ink_fraction(img) >= MIN_INK_FRAC


def crop_line_window(img: np.ndarray, rng: np.random.Generator, ratio: tuple[float, float]):
    """Random full-height window of width ``h * U(ratio)`` from a line image."""
    h, w = img.shape[:2]
    cw = int(min(w, max(8, h * rng.uniform(*ratio))))
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    return img[:, x0 : x0 + cw]


def crop_page_block(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random native-resolution window (25-50 % of the width, strip-shaped) from a page."""
    h, w = img.shape[:2]
    cw = int(w * rng.uniform(0.25, 0.5))
    ch = int(min(h, cw * rng.uniform(0.15, 0.6)))
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    y0 = int(rng.integers(0, max(1, h - ch + 1)))
    return img[y0 : y0 + ch, x0 : x0 + cw]


def compose_line(chars: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Concatenate isolated character images into one line (common height, random gaps)."""
    hgt = max(c.shape[0] for c in chars)
    fill = np.median(np.concatenate([c.reshape(-1, 3) for c in chars]), axis=0).astype(np.uint8)
    parts = []
    for i, c in enumerate(chars):
        scale = hgt / c.shape[0] * rng.uniform(0.85, 1.0)
        c = cv2.resize(c, (max(1, round(c.shape[1] * scale)), max(1, round(c.shape[0] * scale))))
        top = int(rng.integers(0, hgt - c.shape[0] + 1))
        col = np.full((hgt, c.shape[1], 3), fill, np.uint8)
        col[top : top + c.shape[0]] = c
        parts.append(col)
        if i < len(chars) - 1:
            gap = int(hgt * rng.uniform(0.0, 0.35))
            parts.append(np.full((hgt, gap, 3), fill, np.uint8))
    return np.concatenate(parts, axis=1)


def lowres(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Downscale so the image height is 16-40 px (never upscales)."""
    h, w = img.shape[:2]
    target = int(rng.integers(16, 41))
    if h <= target:
        return img
    s = target / h
    return cv2.resize(img, (max(1, round(w * s)), target), interpolation=cv2.INTER_AREA)


def make_variant(
    img: np.ndarray, kind: str, rng: np.random.Generator, lowres_prob: float = 0.3
) -> tuple[str, np.ndarray] | None:
    """One random format variant of a ``line`` or ``page`` image (None if no ink / n/a)."""
    if kind == "line":
        if rng.random() < 0.7:
            name, out = "word", crop_line_window(img, rng, (1.5, 4.0))
        else:
            name, out = "glyph", crop_line_window(img, rng, (0.8, 1.3))
    elif kind == "page":
        name, out = "block", crop_page_block(img, rng)
    else:
        return None
    if not has_ink(out):
        return None
    if rng.random() < lowres_prob:
        name, out = f"{name}+lowres", lowres(out, rng)
    return name, out
