"""Render a target-language sentence into a detected quad.

Core steps:
1. pick a font from the :class:`FontPool` for the text's script,
2. render the text on a transparent RGBA layer sized to the quad, with
   shrink-to-fit font sizing and greedy word wrap,
3. warp the layer into the quad with a homography
   (``cv2.getPerspectiveTransform`` + ``warpPerspective``),
4. sample the ink color from the pixels surrounding the quad (median of a
   dilated ring), alpha-blend, optionally add a soft shadow.

Shaping: complex scripts (Arabic/Hebrew/Indic/Thai) need HarfBuzz via libraqm.
We check ``PIL.features.check("raqm")``; when it is False we fall back to
``arabic_reshaper`` + ``python-bidi`` for Arabic/Hebrew (if installed) and
document the degradation for other scripts.
"""

from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from lr_model.augment.detect import Quad, order_corners

# ---------------------------------------------------------------------------
# Scripts
# ---------------------------------------------------------------------------

SCRIPT_RANGES: list[tuple[str, int, int]] = [
    ("hebrew", 0x0590, 0x05FF),
    ("arabic", 0x0600, 0x06FF),
    ("arabic", 0x0750, 0x077F),
    ("arabic", 0xFB50, 0xFDFF),
    ("arabic", 0xFE70, 0xFEFF),
    ("devanagari", 0x0900, 0x097F),
    ("thai", 0x0E00, 0x0E7F),
    ("greek", 0x0370, 0x03FF),
    ("cyrillic", 0x0400, 0x04FF),
    ("latin", 0x0041, 0x024F),
    ("latin", 0x1E00, 0x1EFF),
    ("han", 0x4E00, 0x9FFF),
    ("han", 0x3400, 0x4DBF),
    ("hiragana", 0x3040, 0x309F),
    ("katakana", 0x30A0, 0x30FF),
    ("hangul", 0xAC00, 0xD7AF),
    ("hangul", 0x1100, 0x11FF),
]

RTL_SCRIPTS = {"arabic", "hebrew"}
# Scripts whose glyphs must be shaped as a run (per-glyph rendering breaks them).
SHAPED_SCRIPTS = {"arabic", "hebrew", "devanagari", "thai"}


def guess_script(text: str) -> str:
    """Majority script of ``text`` by Unicode ranges ('latin' default)."""
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for name, lo, hi in SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
    if not counts:
        return "latin"
    # Any kana ⇒ Japanese (Japanese sentences almost always contain kana; a pure
    # han string is Chinese). Routing to "japanese" makes FontPool pick the JP font.
    if counts.get("hiragana") or counts.get("katakana"):
        return "japanese"
    return max(counts, key=counts.get)  # type: ignore[arg-type]


def is_rtl(script: str) -> bool:
    return script in RTL_SCRIPTS


def raqm_available() -> bool:
    """True when Pillow has libraqm (HarfBuzz+FriBiDi) — needed for proper
    shaping of Arabic/Hebrew/Indic/Thai and RTL layout."""
    return bool(features.check("raqm"))


def shape_text(text: str, script: str, lang: str | None) -> tuple[str, dict]:
    """Return (text, draw_kwargs) for PIL ``draw.text``.

    With raqm we pass ``direction``/``language`` and let HarfBuzz shape.
    Without raqm we fall back to arabic_reshaper+python-bidi for Arabic/Hebrew
    when those packages are installed; other shaped scripts are rendered as-is
    (degraded joining — documented limitation).
    """
    kwargs: dict = {}
    if raqm_available():
        if is_rtl(script):
            kwargs["direction"] = "rtl"
        if lang:
            kwargs["language"] = lang
        return text, kwargs
    if script in RTL_SCRIPTS:
        try:
            import arabic_reshaper  # type: ignore
            from bidi.algorithm import get_display  # type: ignore

            return get_display(arabic_reshaper.reshape(text)), kwargs
        except Exception:
            pass
    return text, kwargs


# ---------------------------------------------------------------------------
# Font pool
# ---------------------------------------------------------------------------

# Filename-keyword → scripts heuristic, used when no fonts.json manifest exists.
_FILENAME_SCRIPT_HINTS: list[tuple[str, list[str]]] = [
    ("caveat", ["latin", "cyrillic", "greek"]),
    ("marckscript", ["latin", "cyrillic"]),
    ("badscript", ["latin", "cyrillic"]),
    ("neucha", ["latin", "cyrillic"]),
    ("amatic", ["latin", "cyrillic", "greek"]),
    ("mynerve", ["greek", "latin"]),
    ("amiri", ["arabic", "latin"]),
    ("arefruqaa", ["arabic", "latin"]),
    ("harmattan", ["arabic", "latin"]),
    ("nastaliq", ["arabic"]),
    ("kalam", ["latin", "devanagari"]),
    ("charmonman", ["thai", "latin"]),
    ("srisakdi", ["thai", "latin"]),
    ("sriracha", ["thai", "latin"]),
    ("pattaya", ["thai", "latin"]),
    ("hebrew", ["hebrew", "latin"]),
    ("rashi", ["hebrew", "latin"]),
    ("playpen", ["hebrew", "latin"]),
    ("mashanzheng", ["han"]),
    ("zhimangxing", ["han"]),
    ("liujianmaocao", ["han"]),
    ("longcang", ["han"]),
    ("kleeone", ["japanese", "han", "latin"]),
    ("yomogi", ["japanese", "latin"]),
    ("kiwimaru", ["japanese", "latin"]),
    ("nanumbrush", ["hangul", "latin"]),
    ("nanumpen", ["hangul", "latin"]),
    ("gaegu", ["hangul", "latin"]),
    ("jua", ["hangul", "latin"]),
]


@dataclass
class FontInfo:
    path: Path
    scripts: list[str]

    @property
    def name(self) -> str:
        return self.path.stem

    def covers(self, text: str) -> bool:
        """True when the font's cmap has a glyph for every non-space character."""
        cmap = _font_cmap(str(self.path))
        return all(ord(c) in cmap for c in text if not c.isspace())


_CMAP_CACHE: dict[str, frozenset[int]] = {}


def _font_cmap(path: str) -> frozenset[int]:
    if path not in _CMAP_CACHE:
        try:
            from fontTools.ttLib import TTFont

            with TTFont(path, lazy=True) as tt:
                _CMAP_CACHE[path] = frozenset(tt.getBestCmap() or {})
        except Exception:  # noqa: BLE001 - unreadable font: treat as covering nothing
            _CMAP_CACHE[path] = frozenset()
    return _CMAP_CACHE[path]


class FontPool:
    """A pool of TTF fonts discovered in one or more directories.

    Script coverage comes from a ``fonts.json`` manifest (``{"file": ["latin",
    ...]}``) when present — write one next to downloaded fonts; otherwise from
    filename heuristics. ``for_script`` prefers handwriting-looking fonts for
    scripts where we have them.
    """

    def __init__(self, dirs: list[str | Path], handwriting_only: bool = False) -> None:
        self.fonts: list[FontInfo] = []
        for d in dirs:
            d = Path(d)
            if not d.is_dir():
                continue
            manifest = self._load_manifest(d)
            for ttf in sorted(d.glob("*.ttf")):
                scripts = manifest.get(ttf.name) or self._hint_scripts(ttf.name)
                self.fonts.append(FontInfo(ttf, scripts))
        if not self.fonts:
            raise FileNotFoundError(f"no .ttf fonts found in {dirs!r}")

    @staticmethod
    def _load_manifest(d: Path) -> dict[str, list[str]]:
        mf = d / "fonts.json"
        if mf.is_file():
            try:
                return json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    @staticmethod
    def _hint_scripts(filename: str) -> list[str]:
        low = filename.lower()
        for key, scripts in _FILENAME_SCRIPT_HINTS:
            if key in low:
                return list(scripts)
        return ["latin"]

    def for_script(
        self, script: str, rng: np.random.Generator | None = None, text: str | None = None
    ) -> FontInfo | None:
        """Pick a font covering ``script`` (random among candidates if rng given).

        Fonts that explicitly list ``script`` win; latin-only fonts are only a
        fallback (they usually lack the target glyphs → tofu boxes). With
        ``text`` the choice is restricted to fonts whose cmap actually covers
        every character (e.g. Vietnamese needs ơ/ư/ạ, missing in many latin
        handwriting fonts); returns None when no font covers it.
        """
        if text is not None:
            covering = [f for f in self.fonts if f.covers(text)]
            if not covering:
                return None
            sub = FontPool.__new__(FontPool)
            sub.fonts = covering
            return sub.for_script(script, rng)
        cands = [f for f in self.fonts if script in f.scripts]
        if not cands:
            cands = [f for f in self.fonts if "latin" in f.scripts]
        if not cands:
            cands = list(self.fonts)

        # Prefer fonts whose *primary* script matches and that look handwriting-ish,
        # so e.g. latin text does not get rendered with a CJK/Hebrew font.
        def _rank(f: FontInfo) -> tuple[int, int]:
            primary = 0 if f.scripts and f.scripts[0] == script else 1
            hw = 0 if any(k in f.path.name.lower() for k, _ in _FILENAME_SCRIPT_HINTS) else 1
            return primary, hw

        cands = sorted(cands, key=_rank)
        best = _rank(cands[0])
        cands = [f for f in cands if _rank(f) == best]  # random only within best group
        if rng is None:
            return cands[0]
        return cands[int(rng.integers(len(cands)))]

    def __len__(self) -> int:
        return len(self.fonts)


# ---------------------------------------------------------------------------
# Text layer rendering (plain)
# ---------------------------------------------------------------------------


def load_font(path: str | Path, size: int, weight: float | None = None) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(path), size)
    if weight is not None:
        try:
            font.set_variation_by_axes([float(weight)])
        except Exception:
            pass  # not a variable font — ignore
    return font


def _wrap(text: str, font: ImageFont.FreeTypeFont, max_w: float) -> list[str]:
    """Greedy word wrap; a single overlong word (CJK has no spaces) is chunked
    by grapheme clusters so it can still break across lines."""
    words = text.split()
    lines: list[str] = []
    cur = ""
    for word in words:
        if font.getlength(word) > max_w:  # overlong word → chunk it
            for chunk in _chunk_word(word, font, max_w):
                trial = chunk if not cur else cur + " " + chunk
                if font.getlength(trial) <= max_w or not cur:
                    cur = trial
                else:
                    lines.append(cur)
                    cur = chunk
            continue
        trial = word if not cur else cur + " " + word
        if font.getlength(trial) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


def _chunk_word(word: str, font: ImageFont.FreeTypeFont, max_w: float) -> list[str]:
    chunks: list[str] = []
    cur = ""
    for cl in cluster_graphemes(word):
        if cur and font.getlength(cur + cl) > max_w:
            chunks.append(cur)
            cur = cl
        else:
            cur += cl
    if cur:
        chunks.append(cur)
    return chunks or [word]


def render_text_layer(
    text: str,
    font_path: str | Path,
    width: int,
    height: int,
    ink_color: tuple[int, int, int],
    lang: str | None = None,
    script: str | None = None,
    max_lines: int = 3,
    supersample: int = 2,
    weight: float | None = None,
) -> np.ndarray:
    """Render ``text`` into an RGBA layer of shape (height, width, 4).

    Font size is shrunk until the greedily wrapped text (≤ ``max_lines``)
    fits the layer. Ink color is BGR-order-agnostic here — it is whatever
    3-tuple the caller passes (we store it as-is into RGB channels).
    """
    script = script or guess_script(text)
    ss = max(1, supersample)
    W, H = max(8, width) * ss, max(8, height) * ss
    layer = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(layer)
    shaped, kw = shape_text(text, script, lang)

    size = int(H * 0.72)
    lines: list[str] = []
    while size > 6:
        font = load_font(font_path, size, weight)
        lines = _wrap(shaped, font, W * 0.92)[:max_lines]
        line_h = int(size * 1.15)
        if len(lines) * line_h <= H * 0.92:
            break
        size -= 1
    font = load_font(font_path, size, weight)
    lines = _wrap(shaped, font, W * 0.92)[:max_lines]
    line_h = int(size * 1.15)
    y0 = (H - len(lines) * line_h) // 2
    for i, line in enumerate(lines):
        lw = font.getlength(line)
        draw.text(((W - lw) / 2, y0 + i * line_h), line, font=font, fill=255, **kw)

    if ss > 1:
        layer = layer.resize((max(8, width), max(8, height)), Image.LANCZOS)
    mask = np.asarray(layer, dtype=np.uint8)
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    rgba[..., 0] = ink_color[0]
    rgba[..., 1] = ink_color[1]
    rgba[..., 2] = ink_color[2]
    rgba[..., 3] = mask
    return rgba


# ---------------------------------------------------------------------------
# Quad geometry, ink sampling, compositing
# ---------------------------------------------------------------------------


def quad_size(quad: Quad) -> tuple[int, int]:
    """(width, height) of the quad's bounding rectangle in reading orientation."""
    q = order_corners(quad.points)
    w = max(_d(q[0], q[1]), _d(q[2], q[3]))
    h = max(_d(q[0], q[3]), _d(q[1], q[2]))
    return max(8, int(round(w))), max(8, int(round(h)))


def _d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(*(a - b)))


def sample_ink_color(
    image_bgr: np.ndarray,
    quad: Quad,
    rng: np.random.Generator | None = None,
    contrast: float = 0.25,
    jitter: int = 12,
) -> tuple[int, int, int]:
    """Sample an ink color from the background ring around the quad.

    Median color of the ring; dark ink on light background and vice versa,
    scaled by ``contrast`` and perturbed by ``jitter``.
    """
    h, w = image_bgr.shape[:2]
    ring = np.zeros((h, w), dtype=np.uint8)
    center = quad.points.mean(axis=0)
    outer = np.round(center + (quad.points - center) * 1.6).astype(np.int32)
    inner = np.round(quad.points).astype(np.int32)
    cv2.fillPoly(ring, [outer], 255)
    cv2.fillPoly(ring, [inner], 0)
    px = image_bgr[ring > 0]
    if len(px) < 10:
        px = image_bgr.reshape(-1, 3)
    bg = np.median(px, axis=0)
    lum = float(bg.mean())
    if lum > 127:
        ink = bg * contrast
    else:
        ink = 255.0 - (255.0 - bg) * contrast
    if rng is not None:
        ink = ink + rng.uniform(-jitter, jitter, size=3)
    return tuple(int(np.clip(c, 0, 255)) for c in ink)  # type: ignore[return-value]


def render_into_quad(
    image_bgr: np.ndarray,
    quad: Quad,
    layer_rgba: np.ndarray,
    shadow: bool = False,
    shadow_offset: int = 2,
    shadow_blur: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp ``layer_rgba`` (sized to the quad) into ``quad`` and alpha-composite.

    Returns (new_image_bgr, full_size_render_mask_uint8) where the mask marks
    pixels covered by rendered text (used by validate.py for coverage).
    """
    img = image_bgr
    H, W = img.shape[:2]
    q = order_corners(quad.points)
    w, h = quad_size(quad)
    if layer_rgba.shape[0] != h or layer_rgba.shape[1] != w:
        layer_rgba = cv2.resize(layer_rgba, (w, h), interpolation=cv2.INTER_AREA)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, q)
    warped = cv2.warpPerspective(
        layer_rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0)
    )
    alpha = warped[..., 3:4].astype(np.float32) / 255.0
    out = img.astype(np.float32)
    if shadow:
        sh_alpha = cv2.warpPerspective(
            (warped[..., 3:4] > 0).astype(np.float32) * 255.0,
            M,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderValue=0,
        )
        sh_alpha = np.roll(sh_alpha, shadow_offset, axis=1)
        k = shadow_blur * 2 + 1
        sh_alpha = cv2.GaussianBlur(sh_alpha, (k, k), shadow_blur) / 255.0
        sh_alpha = np.clip(sh_alpha * 0.35, 0, 1)[..., None]
        out = out * (1 - sh_alpha) + 0 * sh_alpha
    out = out * (1 - alpha) + warped[..., :3].astype(np.float32) * alpha
    mask = (warped[..., 3] > 10).astype(np.uint8) * 255
    return np.clip(out, 0, 255).astype(np.uint8), mask


def render_sentence_into_quad(
    image_bgr: np.ndarray,
    quad: Quad,
    text: str,
    font: FontInfo,
    lang: str | None = None,
    rng: np.random.Generator | None = None,
    shadow: bool = False,
    handwriting_layer: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """High-level helper: sample ink, build layer, warp+composite into quad.

    ``handwriting_layer`` (optional, pre-rendered by handwriting.py at the
    quad's size) replaces the plain text layer.
    """
    w, h = quad_size(quad)
    ink = sample_ink_color(image_bgr, quad, rng)
    if handwriting_layer is not None:
        layer = handwriting_layer
    else:
        layer = render_text_layer(text, font.path, w, h, ink, lang=lang)
    out, mask = render_into_quad(image_bgr, quad, layer, shadow=shadow)
    return out, mask, ink


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------


def cluster_graphemes(text: str) -> list[str]:
    """Split text into grapheme-ish clusters (base char + combining marks)."""
    clusters: list[str] = []
    for ch in text:
        if clusters and unicodedata.combining(ch):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


def text_width_height(
    text: str, font: ImageFont.FreeTypeFont, line_h: float
) -> tuple[float, float]:
    return float(font.getlength(text)), float(line_h)


def angle_of_quad(quad: Quad) -> float:
    q = order_corners(quad.points)
    return float(math.degrees(math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0])))
