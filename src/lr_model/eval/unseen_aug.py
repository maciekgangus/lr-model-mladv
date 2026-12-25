"""Degradations that training never applies, for the frozen evaluation set only.

Training already uses rotation, contrast, grey, Gaussian blur, inversion,
lighting gradients, shadows, Gaussian noise, JPEG and perspective
(``dataset.augment_uint8``, ``augment.bgswap.photo_effects``). Each op here is a
different kind of damage. Nothing under ``lr_model.train``, ``lr_model.data``
or ``lr_model.augment`` may import this module; ``tests/test_unseen_aug.py``
checks that.
"""

from __future__ import annotations

import cv2
import numpy as np


def _ink(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = g < t
    return dark if dark.mean() < 0.5 else ~dark


def fax(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hard black-and-white, salt-and-pepper dots and horizontal scan streaks."""
    out = np.where(_ink(img), 0, 255).astype(np.uint8)
    dots = rng.random(out.shape) < rng.uniform(0.005, 0.02)
    out[dots] = 255 - out[dots]
    for y in rng.integers(0, out.shape[0], int(rng.integers(1, 4))):
        out[y] = 0 if rng.random() < 0.5 else 255
    return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)


def motion_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = int(rng.integers(7, 13))
    k = np.zeros((n, n), np.float32)
    k[n // 2] = 1.0
    m = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1.0)
    k = cv2.warpAffine(k, m, (n, n))
    return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))


def odd_ink(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ink recoloured to saturated red, green or purple."""
    colour = np.array([(200, 20, 30), (20, 140, 40), (120, 30, 160)][rng.integers(3)], np.float32)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    paper = np.percentile(g, 90)
    a = np.clip((paper - g) / max(paper - g.min(), 1e-3), 0, 1)[..., None]
    return (img * (1 - a) + colour * a).clip(0, 255).astype(np.uint8)


def screen_moire(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A photo of a screen: interference fringes and an RGB subpixel grid."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    f, a = rng.uniform(0.15, 0.5), rng.uniform(0, np.pi)
    fringe = np.sin(f * (np.cos(a) * xx + np.sin(a) * yy)) * rng.uniform(12, 30)
    out = img.astype(np.float32) + fringe[..., None]
    for c in range(3):
        out[:, c::3, c] *= 1.15
    return out.clip(0, 255).astype(np.uint8)


def photocopy(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Three grey levels, dark toner specks and a grey edge band."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = (np.round(g / 127.5) * 127.5).clip(0, 255).astype(np.uint8)
    specks = rng.random(g.shape) < rng.uniform(0.002, 0.01)
    g[cv2.dilate(specks.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = 30
    band = int(rng.integers(2, max(3, g.shape[0] // 6)))
    g[:band] = (g[:band] * 0.6).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def crease(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A fold across the line: a dark seam with a light edge beside it."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    x0 = rng.uniform(0.1, 0.9) * w
    slope = rng.uniform(-0.3, 0.3)
    xx = np.arange(w)[None, :] - (x0 + slope * np.arange(h)[:, None])
    out *= (1 - 0.45 * np.exp(-(xx**2) / 4.0))[..., None]
    out += (40 * np.exp(-((xx - 3) ** 2) / 6.0))[..., None]
    return out.clip(0, 255).astype(np.uint8)


OPS = (fax, motion_blur, odd_ink, screen_moire, photocopy, crease)


def unseen_augment(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    """Two different ops from :data:`OPS`, in random order; returns their names too."""
    picks = rng.choice(len(OPS), 2, replace=False)
    for i in picks:
        img = OPS[i](img, rng)
    return img, [OPS[i].__name__ for i in picks]
