"""Background swap: put a sample's handwriting on a background from *any* language.

Each source has its own paper, scanner, lighting and camera. With few sources
per language, a classifier can name the language from the background alone
(e.g. "phone photo of a page" = ru, "yellowed scan" = pt). This augmentation
cuts the ink out of a training image with a soft alpha mask and composites it,
with a random ink colour, onto:

* a background from a shared pool (``data/processed/backgrounds``) built from
  random training images of *all* sources with the text removed
  (``scripts/build_bg_pool.py``), or
* a synthetic paper canvas (:func:`lr_model.augment.synth_lines.paper_background`),

and then adds random photo effects (uneven lighting, shadow, perspective,
sensor noise, JPEG). It works on the cached RGB uint8 squares used in
training. When the ink mask is implausible (low-contrast photo, empty image,
the mask covers most of the image), the image is returned unchanged.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from lr_model.augment.inpaint import estimate_background
from lr_model.augment.synth_lines import INKS, OLD_INKS, paper_background

INK_FRAC_RANGE = (0.005, 0.4)  # plausible share of ink pixels in a text image


def ink_alpha(img: np.ndarray) -> np.ndarray | None:
    """Soft ink mask in [0, 1] (float32, HxW) for an RGB uint8 image, or None.

    Ink is whatever differs from the estimated background in the text's
    polarity (dark on light or light on dark). The alpha ramps between a noise
    floor and a fraction of the strong-ink contrast, keeping anti-aliased
    stroke edges. None when the ink share is outside ``INK_FRAC_RANGE``.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = cv2.cvtColor(estimate_background(img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    dark_ink = float(np.median(gray)) >= float(gray.mean())
    diff = (bg - gray) if dark_ink else (gray - bg)
    hi = float(np.percentile(diff, 99.5))
    if hi < 25:  # no stroke stands out from the paper
        return None
    lo = max(6.0, 0.15 * hi)  # low floor: faint thin strokes on pages must survive
    alpha = np.clip((diff - lo) / max(0.5 * hi - lo, 1.0), 0.0, 1.0)
    frac = float((alpha > 0.5).mean())
    if not INK_FRAC_RANGE[0] <= frac <= INK_FRAC_RANGE[1]:
        return None
    return alpha


class BackgroundPool:
    """Background images (any size) read lazily from a directory."""

    def __init__(self, directory: str | Path | None):
        d = Path(directory) if directory else None
        self.paths = sorted(d.glob("*.jpg")) if d and d.is_dir() else []

    def __len__(self) -> int:
        return len(self.paths)

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray | None:
        """Random background crop of ``size`` x ``size`` (RGB), flipped/tinted; None if empty."""
        if not self.paths:
            return None
        img = cv2.imread(str(self.paths[int(rng.integers(len(self.paths)))]), cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        s = int(min(h, w) * rng.uniform(0.5, 1.0))
        y, x = int(rng.integers(0, h - s + 1)), int(rng.integers(0, w - s + 1))
        img = cv2.resize(img[y : y + s, x : x + s], (size, size), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:  # backgrounds have no reading direction
            img = img[:, ::-1]
        if rng.random() < 0.5:
            img = img[::-1]
        tint = rng.uniform(0.85, 1.15, 3) * rng.uniform(0.85, 1.1)
        return np.clip(img.astype(np.float32) * tint, 0, 255).astype(np.uint8)


def photo_effects(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random camera-like degradations on an RGB uint8 square."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    if rng.random() < 0.5:  # uneven lighting: linear gradient times vignette
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ang = rng.uniform(0, 2 * np.pi)
        g = (np.cos(ang) * xx / w + np.sin(ang) * yy / h) * rng.uniform(0.1, 0.45)
        r = ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2) * rng.uniform(0.0, 0.8)
        out *= (1.0 - g - r + g.mean())[..., None]
    if rng.random() < 0.25:  # soft shadow from a half-plane
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = rng.uniform(0, 2 * np.pi)
        edge = np.cos(a) * (xx - w * rng.uniform(0.2, 0.8)) + np.sin(a) * (
            yy - h * rng.uniform(0.2, 0.8)
        )
        shade = 1.0 - rng.uniform(0.2, 0.5) / (1.0 + np.exp(-edge / rng.uniform(5, 40)))
        out *= shade[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:  # mild perspective
        # corners move by the short side, or a long line gets sheared verticals
        d = rng.uniform(0, 0.06, (4, 2)) * (min(w, h), h)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32(src + d * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]))
        out = cv2.warpPerspective(
            out, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REFLECT
        )
    if rng.random() < 0.4:
        noise = rng.normal(0, rng.uniform(2, 10), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(15, 90))])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return out


def elastic_alpha(alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Smooth random displacement of the ink (writer-style jitter, text stays legible)."""
    h, w = alpha.shape
    sigma = rng.uniform(6, 12)
    mag = rng.uniform(1.5, 4.0)
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    dx *= mag / (np.abs(dx).max() + 1e-6)
    dy *= mag / (np.abs(dy).max() + 1e-6)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(alpha, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


MIN_RESTYLE_RADIUS = 1.5  # px at 384; thinner (page) strokes break up when redrawn


def stroke_radius(alpha: np.ndarray) -> float:
    """Typical half stroke width of the ink in pixels (median distance on the ink core)."""
    binary = (alpha > 0.5).astype(np.uint8)
    if not binary.any():
        return 0.0
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    core = dist[(dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (binary > 0)]
    return float(np.median(core)) if core.size else 0.0


def morph_skeleton(binary: np.ndarray, max_iter: int = 20) -> np.ndarray:
    """Morphological (Lantuejoul) skeleton of a uint8 0/255 mask, core OpenCV only."""
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    skel = np.zeros_like(binary)
    cur = binary.copy()
    for _ in range(max_iter):
        if not cur.any():
            break
        opened = cv2.morphologyEx(cur, cv2.MORPH_OPEN, k)
        skel |= cv2.subtract(cur, opened)
        cur = cv2.erode(cur, k)
    return skel


def redraw_strokes(alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Skeletonise the ink and redraw it with a random pen width (pen/scanner style removed).

    Returns ``alpha`` unchanged when the skeleton is empty.
    """
    binary = (alpha > 0.5).astype(np.uint8) * 255
    skel = morph_skeleton(binary)
    if not skel.any():
        return alpha
    # new pen relative to the original stroke (page text has 1-px strokes;
    # a fixed pen would turn it into blobs)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    radius = float(np.median(dist[skel > 0])) * rng.uniform(0.6, 1.5)
    d = max(1, int(round(2 * radius)))
    pen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    out = cv2.dilate(skel, pen).astype(np.float32) / 255.0
    return cv2.GaussianBlur(out, (0, 0), rng.uniform(0.4, 0.9))  # anti-aliased edges


def swap_background(
    img: np.ndarray,
    pool: BackgroundPool,
    rng: np.random.Generator,
    restyle_p: float = 0.0,
    era: str | None = None,
) -> np.ndarray:
    """Composite ``img``'s ink onto a new background (RGB uint8 in and out, any shape).

    With ``era`` ("aged" or "modern") the background is always a synthetic sheet
    of that era, and an aged sheet gets faded brown ink; training sends lines of
    historical sources to modern paper and modern lines to old paper, so the age
    of a document stops telling the language.

    With probability ``restyle_p`` the ink is also restyled: elastic jitter and
    a skeleton redraw with a random pen width - only for strokes at least
    ``MIN_RESTYLE_RADIUS`` thick (line/word crops; page text would break up).
    """
    alpha = ink_alpha(img)
    if alpha is None:
        return img
    restyled = (
        bool(restyle_p) and rng.random() < restyle_p and stroke_radius(alpha) >= MIN_RESTYLE_RADIUS
    )
    if restyled:
        if rng.random() < 0.7:
            alpha = elastic_alpha(alpha, rng)
        if rng.random() < 0.7:
            alpha = redraw_strokes(alpha, rng)
    h, w = img.shape[:2]
    bg = pool.sample(max(h, w), rng) if era is None and rng.random() < 0.5 else None
    if bg is not None and bg.shape[:2] != (h, w):  # a line: a random band of the square
        y = int(rng.integers(0, bg.shape[0] - h + 1)) if bg.shape[0] > h else 0
        x = int(rng.integers(0, bg.shape[1] - w + 1)) if bg.shape[1] > w else 0
        bg = bg[y : y + h, x : x + w]
    if bg is None:
        bg = paper_background(h, w, rng, era)
    if rng.random() < 0.3 and not restyled:  # keep the original ink colours ...
        ink = img.astype(np.float32)
        level = float(ink[alpha > 0.8].mean()) if (alpha > 0.8).any() else 0.0
        if bg.mean() >= 110 and level > bg.mean() - 60:  # ... darkened to stay readable
            ink *= max(bg.mean() - 60, 10) / level
    else:
        inks = OLD_INKS if era == "aged" else INKS
        base = np.array(inks[int(rng.integers(len(inks)))], np.float32)
        ink = np.clip(base + rng.normal(0, 12, 3), 0, 255)[None, None, :]
        # light background but dark ink (or vice versa) keeps the text readable
        if bg.mean() < 110:
            ink = 255.0 - ink
        else:  # light sepia on yellowed paper would vanish
            ink = np.minimum(ink, max(bg.mean() - 60, 10))
    if rng.random() < 0.2:  # thicker strokes only: eroding erases 1-px page text
        alpha = cv2.dilate(alpha, np.ones((2, 2), np.uint8))
    a = alpha[..., None] * rng.uniform(0.85, 1.0)
    out = bg.astype(np.float32) * (1.0 - a) + ink * a
    return photo_effects(np.clip(out, 0, 255).astype(np.uint8), rng)
