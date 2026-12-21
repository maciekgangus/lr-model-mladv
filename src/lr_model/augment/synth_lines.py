"""Synthetic handwriting-style text lines for every language (coverage aug).

The handwriting sources cover each script in only one or two *formats*
(e.g. Devanagari only as printed white-on-black lines, Hebrew only as
isolated letters), so a classifier learns "short handwritten line on light
paper" = vi. Rendering corpus sentences with handwriting fonts + per-glyph
jitter (:mod:`lr_model.augment.handwriting`) on the *same* randomised paper
backgrounds for all languages puts every script into that format without
creating a per-language visual cue.
"""

from __future__ import annotations

import cv2
import numpy as np

from lr_model.augment.handwriting import HandwritingStyle, render_handwriting_layer
from lr_model.augment.render import FontPool, guess_script

INKS = [(20, 20, 20), (25, 35, 110), (15, 40, 80), (60, 60, 60), (10, 20, 60)]  # RGB


def handwriting_fonts(dirs: list[str]) -> FontPool:
    """Font pool without the printed Noto fallbacks (handwriting faces only)."""
    pool = FontPool(dirs)
    pool.fonts = [f for f in pool.fonts if "noto" not in f.path.name.lower()]
    return pool


# faded iron-gall and sepia inks of old manuscripts (RGB)
OLD_INKS = [(92, 64, 40), (110, 80, 50), (70, 52, 38), (120, 100, 80)]
# paper base colours (RGB): white, cream, aged yellow, kraft, recycled grey, pastels
AGED_PAPERS = [1, 2, 3]  # indices into PAPERS
PAPERS = [
    (245, 245, 242),
    (240, 234, 214),
    (226, 210, 168),
    (196, 164, 118),
    (214, 214, 208),
    (232, 240, 250),
    (250, 236, 236),
    (236, 248, 232),
    (250, 246, 210),
]


def _smooth_noise(h: int, w: int, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Zero-mean noise in about [-1, 1] with blobs of ``scale`` pixels."""
    sh, sw = max(2, int(h / scale) + 2), max(2, int(w / scale) + 2)
    small = rng.standard_normal((sh, sw)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) / 2.0


def paper_background(
    h: int, w: int, rng: np.random.Generator, era: str | None = None
) -> np.ndarray:
    """Paper-like RGB canvas: one of several paper stocks with fibre texture and
    blotchy ageing, optionally a ruling (lines, margin, grid, dots), stains,
    a fold crease and darkened edges.

    ``era="aged"`` draws an old sheet (yellowed stock, heavy blotches, stains,
    dark edges, no ruling), ``era="modern"`` a fresh one (light stock, ruled
    more often, no stains or dark edges); None mixes both.
    """
    aged, modern = era == "aged", era == "modern"
    stocks = AGED_PAPERS if aged else [i for i in range(len(PAPERS)) if i not in AGED_PAPERS]
    pick = stocks[int(rng.integers(len(stocks)))] if era else int(rng.integers(len(PAPERS)))
    base = np.array(PAPERS[pick], np.float32)
    base = base * rng.uniform(0.9, 1.04) + rng.uniform(-8, 8, 3)
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    img += rng.normal(0, rng.uniform(1, 5), (h, w, 1))  # fibre grain
    blotch = rng.uniform(8, 22) if aged else rng.uniform(1, 6) if modern else rng.uniform(2, 14)
    img += (_smooth_noise(h, w, rng, rng.uniform(8, 40)) * blotch)[..., None]
    if not aged and rng.random() < (0.7 if modern else 0.5):  # ruling
        color = np.array([rng.uniform(110, 200), rng.uniform(150, 210), rng.uniform(190, 245)])
        step = int(rng.integers(max(8, h // 3), max(9, h)))
        y0, kind = int(rng.integers(0, step)), rng.choice(["lines", "grid", "dots", "margin"])
        if kind == "dots":
            img[y0::step, int(rng.integers(0, step)) :: step] = color
        else:
            img[y0::step, :] = color
        if kind == "grid":
            img[:, int(rng.integers(0, step)) :: step] = color
        if kind == "margin":
            x = int(rng.integers(0, max(1, w // 4)))
            img[:, x : x + 2] = (215, 90, 90)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(
        0 if modern else int(rng.poisson(1.5 if aged else 0.6))
    ):  # stains: soft blots and coffee rings
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = rng.uniform(0.3, 2.0) * h
        d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / r
        blot = np.exp(-(d**2) * 2) if rng.random() < 0.6 else np.exp(-((d - 1) ** 2) * 60)
        img -= blot[..., None] * rng.uniform(10, 40) * np.array([0.6, 0.9, 1.4])
    if rng.random() < 0.15:  # fold crease: a thin dark line with a bright edge
        x = rng.uniform(0.1, 0.9) * w
        d = xx - x - (yy - h / 2) * rng.uniform(-0.3, 0.3)
        img -= (np.exp(-(d**2) / 2) * 35 - np.exp(-((d - 2) ** 2) / 4) * 12)[..., None]
    if not modern and rng.random() < (
        0.7 if aged else 0.3
    ):  # darker edges of an old or photographed sheet
        edge = np.minimum(np.minimum(yy, h - 1 - yy) / h, np.minimum(xx, w - 1 - xx) / h)
        img *= (1 - rng.uniform(0.1, 0.35) * np.exp(-edge * rng.uniform(2, 6)))[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def render_synth_line(
    text: str,
    lang: str,
    fonts: FontPool,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Render ``text`` as a handwriting-style line on paper (RGB uint8), or None.

    None when no font covers the text (avoids tofu boxes).
    """
    font = fonts.for_script(guess_script(text), rng, text=text)
    if font is None:
        return None
    h = int(rng.integers(40, 112))
    w = int(np.clip(h * 0.55 * len(text) * rng.uniform(0.8, 1.2), h * 2, h * 30))
    style = HandwritingStyle(
        rot_deg=rng.uniform(1, 6),
        scale_jitter=rng.uniform(0.05, 0.18),
        baseline_curve=rng.uniform(0.0, 0.2),
        slant=float(np.tan(np.radians(rng.uniform(-12, 12)))),
        bleed_sigma=rng.uniform(0.3, 1.0),
    )
    ink = INKS[int(rng.integers(len(INKS)))]
    layer = render_handwriting_layer(text, str(font.path), w, h, ink, lang, style, rng)
    alpha = layer[..., 3:4].astype(np.float32) / 255.0
    if alpha.max() < 0.2:
        return None
    pad_y, pad_x = int(h * rng.uniform(0.05, 0.4)), int(h * rng.uniform(0.05, 0.5))
    bg = paper_background(h + 2 * pad_y, w + 2 * pad_x, rng)
    roi = bg[pad_y : pad_y + h, pad_x : pad_x + w].astype(np.float32)
    roi = roi * (1 - alpha) + layer[..., :3].astype(np.float32) * alpha
    bg[pad_y : pad_y + h, pad_x : pad_x + w] = roi.astype(np.uint8)
    return cv2.cvtColor(bg, cv2.COLOR_RGB2BGR)
