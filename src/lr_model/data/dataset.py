"""PyTorch dataset over a manifest split (torch imported lazily).

Without the ``ml`` extra installed, importing this module still works —
``ManifestDataset`` raises a clear ImportError only when instantiated.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from lr_model.data.build_manifest import PROCESSED_DIR, TARGET_LANGS
from lr_model.data.preprocess import line_canvas, load_row_image, preprocess_bgr, preprocess_row

try:  # torch is in the 'ml' extra
    import torch
    from torch.utils.data import Dataset

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on environment
    torch = None
    Dataset = object  # type: ignore[assignment,misc]
    _HAS_TORCH = False


def label_map(langs: list[str] | None = None) -> dict[str, int]:
    langs = langs or TARGET_LANGS
    return {lang: i for i, lang in enumerate(langs)}


def require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "torch is required for lr_model.data.dataset — install the 'ml' extra: "
            "'uv sync --extra dev --extra ml' (on the GPU box)"
        )


# sources of old manuscripts and archival records (checked against data/lines_v2)
HISTORICAL_SOURCES = (
    "aarhus_da",
    "catmus",
    "da_diem",
    "de_kurrent",
    "el_manuscript",
    "en_bentham",
    "es_hist",
    "et_lines",
    "fr_belfort",
    "he_biblia",
    "kmnist",
    "lam_it",  # Muratori letters, 18th century
    "nl_voc",
    "pt_hist",
    "sv_riksarkivet",
)


def is_historical(source: str) -> bool:
    return source.startswith(HISTORICAL_SOURCES)


SYNTH_V2 = "synth_v2"  # rendered on the fly by augment.synth_lines.render_synth_line_v2


def augment_uint8(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light photometric/geometric train augmentation on an RGB uint8 square.

    No flips (mirrored text is not text in that language).
    """
    h, w = img.shape[:2]
    if rng.random() < 0.7:
        # +-6 deg on a square; a long line gets less, or the rotation lifts its ends out
        angle = rng.uniform(-6, 6) * min(1.0, 4 * h / w)
        scale = rng.uniform(0.8, 1.08)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        m[:, 2] += rng.uniform(-0.04, 0.04, 2) * (w, h)
        img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.6:
        alpha, beta = rng.uniform(0.65, 1.35), rng.uniform(-35, 35)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if rng.random() < 0.25:  # gamma / tone curve (faded vs heavy-ink scans)
        gamma = float(np.exp(rng.uniform(-0.7, 0.7)))
        lut = np.clip((np.arange(256, dtype=np.float32) / 255.0) ** gamma * 255.0, 0, 255).astype(
            np.uint8
        )
        img = cv2.LUT(img, lut)
    if rng.random() < 0.15:  # hard high-contrast / binarised scan curve
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        lo, hi = np.percentile(g, [rng.uniform(5, 25), rng.uniform(75, 95)])
        stretched = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(
            np.uint8
        )
        img = cv2.cvtColor(stretched, cv2.COLOR_GRAY2RGB)
    if rng.random() < 0.15:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3) if rng.random() < 0.7 else (5, 5), 0)
    if rng.random() < 0.2:  # polarity: light-on-dark text exists in every language
        img = 255 - img
    return img


def chain_words(imgs: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Concatenate several word crops of the same source into one full text line."""
    if len(imgs) <= 1:
        return imgs[0]
    h = imgs[0].shape[0]
    paper = np.median(imgs[0].reshape(-1, 3), axis=0).astype(np.uint8)
    parts: list[np.ndarray] = []
    for idx, im in enumerate(imgs):
        if im.shape[0] != h:
            nw = max(1, round(im.shape[1] * h / max(im.shape[0], 1)))
            im = cv2.resize(im, (nw, h), interpolation=cv2.INTER_AREA)
        parts.append(im)
        if idx < len(imgs) - 1:
            gap = max(4, int(h * rng.uniform(0.25, 0.55)))
            parts.append(np.full((h, gap, 3), paper, np.uint8))
    return np.concatenate(parts, axis=1)


def not_a_line(row: dict) -> bool:
    """A crop from a page source less than 1.5x as wide as high: a whole page or
    paragraph that the line segmentation left in one piece (about 5 of 130,000 page
    crops in lines_v2). Line and word sources keep their short lines."""
    from lr_model.data.lines import PAGE_SOURCES

    w, h = row.get("width"), row.get("height")
    return bool(w and h and row.get("source") in PAGE_SOURCES and w < 1.5 * h)


class ManifestDataset(Dataset):  # type: ignore[misc]
    """Reads rows {"image", "language", "boxes"?, ...} -> (uint8 CHW tensor, label).

    Preprocessing is :func:`lr_model.data.preprocess.preprocess_row` (quad
    crop + fold + letterbox). If ``cache_dir`` holds a pre-rendered JPEG for a
    row (``lr_model.data.cache``) it is used instead. Rows whose language is
    not in ``langs`` are dropped (an unknown label would crash the loss).
    Normalisation is done on the GPU inside the model. With ``bg_swap_p`` > 0
    (train only) that share of samples gets its ink composited onto a random
    background (:mod:`lr_model.augment.bgswap`, pool in ``bg_dir``). With
    ``distort_p`` > 0 (train only) that share of raw images is first distorted
    (:mod:`lr_model.augment.distort`: stroke width, slant, elastic wobble).
    With ``mix_p`` > 0 (train, lines only) that share of lines first has its
    content changed (:mod:`lr_model.augment.mix`: words reordered, spliced with
    another line of the same language, bleed-through, broken ink, cutout).
    With ``era_swap_p`` > 0 that share of background swaps crosses eras: lines
    of historical sources (:data:`HISTORICAL_SOURCES`) go onto modern paper,
    modern lines onto aged paper with faded ink.
    """

    def __init__(
        self,
        rows: list[dict],
        root: str | Path = PROCESSED_DIR,
        image_size: int = 384,
        langs: list[str] | None = None,
        train: bool = False,
        cache_dir: str | Path | None = None,
        page_mode: str = "full",
        bg_swap_p: float = 0.0,
        bg_dir: str | Path | None = None,
        restyle_p: float = 0.0,
        distort_p: float = 0.0,
        line_size: tuple[int, int] | None = None,
        mix_p: float = 0.0,
        era_swap_p: float = 0.0,
        font_dirs: list[str | Path] | None = None,
    ) -> None:
        require_torch()
        self.langs = label_map(langs)
        self.rows = [
            r for r in rows if r.get("language") in self.langs and not (line_size and not_a_line(r))
        ]
        self.n_dropped = len(rows) - len(self.rows)
        self.root = Path(root)
        self.image_size = image_size
        self.train = train
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.page_mode = page_mode
        self.bg_swap_p = bg_swap_p if train else 0.0
        self.bg_dir = bg_dir
        self.restyle_p = restyle_p
        self.distort_p = distort_p if train else 0.0
        self.mix_p = mix_p if train else 0.0
        self.era_swap_p = era_swap_p
        # splice and bleed-through partners: real lines of the same language and
        # source, so the joined halves share paper, pen and scale; a synthetic line
        # is never pasted into a real one
        self._mates: dict[tuple[str, str], list[int]] = {}
        for i, r in enumerate(self.rows):
            if r.get("source") not in ("synth", SYNTH_V2):
                self._mates.setdefault((r["language"], r["source"]), []).append(i)
        # (height, width): the whole line at a fixed height instead of a folded square
        self.line_size = tuple(line_size) if line_size else None
        self._pool = None  # BackgroundPool, opened lazily in each worker
        # set to an int for repeatable train augmentation (the frozen eval set)
        self.seed: int | None = None
        # synth_v2 rows hold only text; the line is rendered at every draw
        self.font_dirs = [str(d) for d in font_dirs or []]
        self._fonts = None
        self._texts: dict[str, list[str]] = {}
        for r in self.rows:
            if r.get("source") == SYNTH_V2:
                self._texts.setdefault(r["language"], []).append(r["text"])

    def __len__(self) -> int:
        return len(self.rows)

    def labels(self) -> list[int]:
        return [self.langs[r["language"]] for r in self.rows]

    def _load(
        self, row: dict, rng: np.random.Generator | None = None, bleed: bool = True
    ) -> np.ndarray:
        if self.line_size:
            synth = row.get("source") == SYNTH_V2
            raw = self._render(row, rng) if synth else load_row_image(row, self.root)
            if raw is None:
                return np.full((*self.line_size, 3), 127, np.uint8)
            real = row.get("source") not in ("synth", SYNTH_V2)
            # Word sources (matan_he_words, iiit_hw_words_hi, pl_forensic, starwiz_ko):
            # chain 3-6 words of the same source into a full line (~85% of draws) so the
            # model learns multi-word lines rather than isolated words in wide padding.
            if (
                real
                and row.get("kind") == "word"
                and rng is not None
                and rng.random() < 0.85
            ):
                mates = self._mates.get((row["language"], row["source"]), [])
                if len(mates) > 1:
                    n_extra = int(rng.integers(2, 6))
                    extras = [raw]
                    for mi in rng.choice(mates, size=min(n_extra, len(mates)), replace=False):
                        w_im = load_row_image(self.rows[int(mi)], self.root)
                        if w_im is not None:
                            extras.append(w_im)
                    raw = chain_words(extras, rng)
            if real and rng is not None and self.mix_p and rng.random() < self.mix_p:
                from lr_model.augment.mix import mix_line

                mates = self._mates.get((row["language"], row["source"]), [])
                other = (
                    load_row_image(self.rows[mates[rng.integers(len(mates))]], self.root)
                    if mates
                    else None
                )
                raw = mix_line(raw, other, rng, bleed)
            if rng is not None and self.distort_p and rng.random() < self.distort_p:
                from lr_model.augment.distort import distort_line

                raw = distort_line(raw, rng)
            return line_canvas(raw, *self.line_size, rng)
        if rng is not None and self.distort_p and rng.random() < self.distort_p:
            from lr_model.augment.distort import distort_line

            raw = load_row_image(row, self.root)
            if raw is not None:
                return preprocess_bgr(distort_line(raw, rng), self.image_size, self.page_mode)
        if self.cache_dir is not None:
            from lr_model.data.cache import cache_path

            p = cache_path(row, self.cache_dir)
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None and img.shape[0] == self.image_size:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = preprocess_row(row, self.root, self.image_size, self.page_mode)
        if img is None:  # unreadable image -> grey placeholder, keep training alive
            img = np.full((self.image_size, self.image_size, 3), 127, np.uint8)
        return img

    def _render(self, row: dict, rng: np.random.Generator | None) -> np.ndarray | None:
        from lr_model.augment.synth_lines import handwriting_fonts, line_text, render_synth_line_v2

        if self._fonts is None:
            self._fonts = handwriting_fonts(self.font_dirs)
            seen: dict[str, object] = {}
            for f in self._fonts.fonts:  # the same face in several directories
                seen.setdefault(f.path.name, f)
            self._fonts.fonts = list(seen.values())
        rng = rng if rng is not None else np.random.default_rng()
        texts = self._texts[row["language"]]
        text = row["text"]
        for _ in range(6):
            img = render_synth_line_v2(line_text(text, rng), row["language"], self._fonts, rng)
            if img is not None:
                return img
            text = texts[int(rng.integers(len(texts)))]
        return None

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        seed = None if self.seed is None else (self.seed, idx)
        rng = np.random.default_rng(seed) if self.train else None
        swap = self.train and self.bg_swap_p and rng.random() < self.bg_swap_p
        img = self._load(row, rng, bleed=not swap)
        if self.train:
            if swap:
                from lr_model.augment.bgswap import BackgroundPool, swap_background

                if self._pool is None:
                    self._pool = BackgroundPool(self.bg_dir)
                era = None
                if self.era_swap_p and rng.random() < self.era_swap_p:
                    era = "modern" if is_historical(row.get("source", "")) else "aged"
                img = swap_background(img, self._pool, rng, self.restyle_p, era)
            img = augment_uint8(img, rng)
        tensor = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return tensor, self.langs[row["language"]]


def load_split(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
