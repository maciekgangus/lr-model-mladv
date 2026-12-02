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


def paper_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Light paper-like RGB canvas: tinted base, noise, optional ruling or grid."""
    grey = rng.uniform(205, 250)  # near-neutral paper with a slight warm/cool tint
    base = grey + rng.uniform(-6, 6, 3)
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    img += rng.normal(0, rng.uniform(1, 6), (h, w, 1))
    if rng.random() < 0.35:  # ruled lines / grid
        color = np.array([rng.uniform(120, 200), rng.uniform(150, 210), rng.uniform(190, 240)])
        step = int(rng.integers(max(8, h // 3), max(9, h)))
        y0 = int(rng.integers(0, step))
        img[y0::step, :] = color
        if rng.random() < 0.4:
            img[:, int(rng.integers(0, step)) :: step] = color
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
