"""Handwriting simulation on top of font rendering.

Strategy (CPU, no GANs required):
1. pick a handwriting font from the pool (OFL handwriting families),
2. per-glyph jitter — rotation / scale / offset per grapheme cluster and a
   curved, noisy baseline,
3. stroke-width variation via the variable-font ``wght`` axis when available
   (``font.set_variation_by_axes``), else a synthetic embolden (dilate alpha),
4. ink bleed — Gaussian blur + multiplicative noise on the text alpha channel
   before compositing.

For scripts that must be shaped as a run (Arabic, Hebrew, Devanagari, Thai —
``SHAPED_SCRIPTS``), per-glyph jitter would break joining/ligatures, so we
render the whole line with libraqm and apply only global perturbations
(slant shear, weight, bleed). A learned model hook (ScrabbleGAN / HWT / HiGAN)
can replace this module later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw

from lr_model.augment.render import (
    SHAPED_SCRIPTS,
    cluster_graphemes,
    guess_script,
    load_font,
    shape_text,
)


@dataclass
class HandwritingStyle:
    """Tunable parameters of the handwriting simulation."""

    rot_deg: float = 5.0  # per-glyph rotation jitter (±deg)
    scale_jitter: float = 0.15  # per-glyph scale jitter (±fraction)
    offset_jitter: float = 0.10  # per-glyph offset jitter (±fraction of line height)
    spacing_jitter: float = 0.10  # advance jitter (±fraction of advance)
    baseline_curve: float = 0.18  # baseline curvature amplitude (fraction of height)
    baseline_noise: float = 0.04  # baseline noise (fraction of height)
    slant: float = 0.0  # global shear (e.g. math.tan(math.radians(8)))
    weight_base: float = 400.0  # variable-font wght base
    weight_jitter: float = 120.0  # wght jitter; 0 disables
    bleed_sigma: float = 0.7  # Gaussian blur sigma on alpha (px, at layer scale)
    bleed_noise: float = 0.18  # multiplicative noise on alpha (0..1)
    extra: dict = field(default_factory=dict)


def _font_supports_variations(font_path: str) -> bool:
    try:
        probe = load_font(font_path, 8)
        axes = probe.get_variation_axes()
        return bool(axes)
    except Exception:
        return False


def _render_whole_line(
    canvas: Image.Image,
    shaped: str,
    font_path: str,
    size: int,
    W: int,
    H: int,
    kw: dict,
    style: HandwritingStyle,
) -> np.ndarray:
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (W * 0.03, H * 0.18),
        shaped,
        font=load_font(font_path, size, style.weight_base),
        fill=255,
        **kw,
    )
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    if style.slant:
        # 2x3 affine; shift by -slant*H/2 so the sheared line stays centred
        shear = np.float32([[1, style.slant, -style.slant * H / 2], [0, 1, 0]])
        arr = cv2.warpAffine(arr, shear, (W, H), borderValue=0)
    return arr


def _render_per_glyph(
    canvas: Image.Image,
    shaped: str,
    font_path: str,
    size: int,
    W: int,
    H: int,
    kw: dict,
    style: HandwritingStyle,
    rng: np.random.Generator,
    variable_font: bool,
) -> np.ndarray:
    clusters = cluster_graphemes(shaped)
    total_w = sum(load_font(font_path, size).getlength(c) for c in clusters) or 1.0
    x = W * 0.03
    t = 0.0
    for c in clusters:
        base_font = load_font(font_path, size)
        adv = float(base_font.getlength(c)) or size * 0.3
        if c == " ":
            x += adv * (1 + rng.uniform(-style.spacing_jitter, style.spacing_jitter))
            t += adv / total_w
            continue
        wgt = style.weight_base
        if variable_font and style.weight_jitter:
            j = rng.uniform(-style.weight_jitter, style.weight_jitter)
            wgt = float(np.clip(wgt + j, 100, 1000))
        gfont = load_font(font_path, size, wgt if variable_font else None)
        gw = int(gfont.getlength(c)) + 2 * size
        gh = int(size * 2.2)
        tile = Image.new("L", (max(4, gw), max(4, gh)), 0)
        ImageDraw.Draw(tile).text((size, size // 2), c, font=gfont, fill=255, **kw)
        rot = rng.uniform(-style.rot_deg, style.rot_deg)
        tile = tile.rotate(rot, resample=Image.BICUBIC, expand=True)
        sc = 1.0 + rng.uniform(-style.scale_jitter, style.scale_jitter)
        if abs(sc - 1.0) > 1e-3:
            tile = tile.resize((max(2, int(tile.width * sc)), max(2, int(tile.height * sc))))
        baseline = (
            H * 0.62
            + style.baseline_curve * H * math.sin(2 * math.pi * t)
            + rng.uniform(-style.baseline_noise, style.baseline_noise) * H
        )
        yo = rng.uniform(-style.offset_jitter, style.offset_jitter) * H
        y = baseline + yo - tile.height * 0.55
        x_off = x + rng.uniform(-style.offset_jitter, style.offset_jitter) * H * 0.3
        canvas.paste(tile, (int(x_off), int(y)), tile)
        x += adv * sc * (1 + rng.uniform(-style.spacing_jitter, style.spacing_jitter))
        t += adv / total_w
    return np.asarray(canvas, dtype=np.float32) / 255.0


def render_handwriting_layer(
    text: str,
    font_path: str,
    width: int,
    height: int,
    ink_color: tuple[int, int, int],
    lang: str | None = None,
    style: HandwritingStyle | None = None,
    rng: np.random.Generator | None = None,
    supersample: int = 2,
    size_frac: float = 0.72,
) -> np.ndarray:
    """Render ``text`` as a simulated handwriting line into an RGBA layer
    of shape (height, width, 4). The font size starts at ``size_frac`` of the
    height; lower it for fonts with tall ascenders or descenders."""
    style = style or HandwritingStyle()
    rng = rng or np.random.default_rng(0)
    script = guess_script(text)
    ss = max(1, supersample)
    W, H = max(8, width) * ss, max(8, height) * ss

    shaped, kw = shape_text(text, script, lang)

    # fit font size to width (whole-line measurement)
    size = int(H * size_frac)
    font = load_font(font_path, size, style.weight_base)
    while size > 6 and font.getlength(shaped) > W * 0.94:
        size = max(6, int(size * 0.95))
        font = load_font(font_path, size, style.weight_base)

    canvas = Image.new("L", (W, H), 0)
    variable_font = _font_supports_variations(font_path)
    if script in SHAPED_SCRIPTS:
        arr = _render_whole_line(canvas, shaped, font_path, size, W, H, kw, style)
    else:
        arr = _render_per_glyph(
            canvas, shaped, font_path, size, W, H, kw, style, rng, variable_font
        )

    # ink bleed: blur + multiplicative noise on the alpha channel
    if style.bleed_sigma > 0:
        k = int(style.bleed_sigma * ss) * 2 + 1
        arr = cv2.GaussianBlur(arr, (k, k), style.bleed_sigma * ss)
    if style.bleed_noise > 0:
        noise = 1.0 + rng.uniform(-style.bleed_noise, style.bleed_noise, size=arr.shape)
        arr = np.clip(arr * noise, 0, 1)

    if ss > 1:
        arr = cv2.resize(arr, (max(8, width), max(8, height)), interpolation=cv2.INTER_AREA)
    rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    rgba[..., 0] = ink_color[0]
    rgba[..., 1] = ink_color[1]
    rgba[..., 2] = ink_color[2]
    rgba[..., 3] = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return rgba
