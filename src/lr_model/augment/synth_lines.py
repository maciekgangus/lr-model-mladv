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


def _ink_v2(rng: np.random.Generator) -> tuple[int, int, int]:
    """Black, grey, blue-black, royal blue or sepia, never red, green or purple
    (those belong to the evaluation's unseen degradations)."""
    kind = rng.choice(
        ["black", "grey", "blueblack", "blue", "sepia"], p=[0.3, 0.15, 0.2, 0.25, 0.1]
    )
    v = rng.uniform(0, 1)
    if kind == "black":
        return tuple(int(x) for x in rng.integers(5, 40, 3))
    if kind == "grey":
        g = int(50 + 70 * v)
        return (g, g, g)
    if kind == "blueblack":
        return (int(10 + 20 * v), int(20 + 30 * v), int(60 + 50 * v))
    if kind == "blue":
        return (int(10 + 40 * v), int(30 + 60 * v), int(120 + 100 * v))
    return OLD_INKS[int(rng.integers(len(OLD_INKS)))]


def _pen(alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pen character on an alpha layer in [0, 1]: fine liner, marker, pencil or ballpoint."""
    kind = rng.choice(["fine", "marker", "pencil", "ballpoint"], p=[0.2, 0.2, 0.2, 0.4])
    if kind == "fine" and alpha.shape[0] > 50:
        alpha = cv2.erode(alpha, np.ones((2, 2), np.uint8))
    elif kind == "marker":
        k = int(rng.integers(2, max(3, alpha.shape[0] // 18)))
        alpha = cv2.GaussianBlur(cv2.dilate(alpha, np.ones((k, k), np.uint8)), (3, 3), 0)
    elif kind == "pencil":
        grain = rng.uniform(0.35, 1.0, alpha.shape).astype(np.float32)
        alpha = alpha * grain * rng.uniform(0.5, 0.85)
    else:  # ballpoint: uneven flow along the stroke
        flow = _smooth_noise(*alpha.shape, rng, rng.uniform(10, 40)) * 0.3 + 0.85
        alpha = alpha * np.clip(flow, 0.4, 1.0)
    return np.clip(alpha, 0, 1)


def line_text(sentence: str, rng: np.random.Generator) -> str:
    """A random span of ``sentence``: 1+ words, or 3-40 characters for text
    written without spaces (Chinese, Japanese, Thai)."""
    words = sentence.split()
    if len(words) < 3 and len(sentence) > 12:  # no spaces between words
        n = int(rng.integers(3, min(40, len(sentence)) + 1))
        i = int(rng.integers(0, len(sentence) - n + 1))
        return sentence[i : i + n]
    n = int(rng.integers(1, len(words) + 1))
    i = int(rng.integers(0, len(words) - n + 1))
    return " ".join(words[i : i + n])


def render_synth_line_v2(
    text: str, lang: str, fonts: FontPool, rng: np.random.Generator
) -> np.ndarray | None:
    """Like :func:`render_synth_line` with much wider variety: any font that
    covers the text, letter spacing, glyph jitter, slant, weight, baseline,
    pen type and ink, on paper of either era. BGR uint8, or None when no font
    covers the text."""
    font = fonts.for_script(guess_script(text), rng, text=text)
    if font is None:
        return None
    h = int(rng.integers(32, 120))
    w = int(np.clip(h * 1.1 * len(text), h * 3, h * 60))  # wide; cropped to the ink below
    style = HandwritingStyle(
        rot_deg=rng.uniform(0, 5),
        scale_jitter=rng.uniform(0.0, 0.12),
        offset_jitter=rng.uniform(0.0, 0.06),
        spacing_jitter=rng.uniform(0.0, 0.15),
        baseline_curve=rng.uniform(0.0, 0.2),
        baseline_noise=rng.uniform(0.0, 0.04),
        slant=float(np.tan(np.radians(rng.uniform(-22, 22)))),
        weight_base=rng.uniform(250, 750),
        weight_jitter=rng.uniform(0, 150),
        bleed_sigma=rng.uniform(0.2, 1.2),
        bleed_noise=rng.uniform(0.05, 0.35),
    )
    ink = _ink_v2(rng)
    layer = render_handwriting_layer(
        text, str(font.path), w, h, ink, lang, style, rng, size_frac=rng.uniform(0.55, 0.85)
    )
    alpha = layer[..., 3].astype(np.float32) / 255.0
    ys, xs = np.nonzero(alpha > 0.1)
    if len(xs) < 10:
        return None
    m = max(2, h // 12)
    alpha = alpha[max(0, ys.min() - m) : ys.max() + m, max(0, xs.min() - m) : xs.max() + m]
    alpha = _pen(alpha, rng)[..., None]
    h, w = alpha.shape[:2]
    pad_y, pad_x = int(h * rng.uniform(0.02, 0.4)), int(h * rng.uniform(0.02, 0.6))
    era = ("aged", "modern", None)[int(rng.integers(3))]
    bg = paper_background(h + 2 * pad_y, w + 2 * pad_x, rng, era)
    roi = bg[pad_y : pad_y + h, pad_x : pad_x + w].astype(np.float32)
    roi = roi * (1 - alpha) + np.array(ink, np.float32) * alpha
    bg[pad_y : pad_y + h, pad_x : pad_x + w] = roi.astype(np.uint8)
    return cv2.cvtColor(bg, cv2.COLOR_RGB2BGR)
