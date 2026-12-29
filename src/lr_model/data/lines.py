"""Build the line dataset (``data/lines_v2``): one handwritten text line per image.

Sources come in four granularities - single characters, words, lines and full
pages - and each source has its own framing (polygon masks with black or white
fill, page borders, paper). A classifier learns those as language cues. This
module brings every source to the same unit:

* page sources: PP-OCRv5 text detection (CPU) finds the lines, each line-shaped
  box becomes a crop; table cells and stray marks are filtered by shape;
* line sources: used as they are (rows with a ground-truth quad are cropped to it);
* word sources: kept as words (``kind: word``), the dataloader can chain them;
* character sources and printed text: dropped.

Every crop then gets the same cleaning: the constant fill outside a polygon
mask is replaced with the paper colour, the crop is trimmed to its ink with a
margin, and scaled to ``LINE_HEIGHT`` px. Rows keep the split of the image
they came from, so lines of one page never land in two splits.

    .venv/bin/python -m lr_model.data.lines --limit 20 --det-model PP-OCRv5_mobile_det
    .venv/bin/python -m lr_model.data.lines --workers 8          # full build, resumable per source
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from lr_model.data.build_manifest import MANIFEST_PATH, PROCESSED_DIR, REPO_ROOT, ROWS_DIR
from lr_model.data.preprocess import load_row_image

OUT_DIR = REPO_ROOT / "data" / "lines_v2"
LINE_HEIGHT = 96
MAX_WIDTH = 4096
MAX_LINES_PER_PAGE = 40

PAGE_SOURCES = {
    "aarhus_da",
    "da_diem",
    "da_modern_pages",
    "hwr200_ru",
    "uk_hw_pages",
    "khatt_paragraphs",
    "pl_pages",
    "ja_office_memo",
    "es_hist_pages",
    "pt_hist_pages",
    "rukopys_uk",  # its quads are far looser than a line
    "vi_hw_ocr",  # paragraphs
    "icdar13_el",  # paragraphs of 4-5 lines
    "firemaker_nl",  # forms, header cut off
    "tb_it",  # Transcribathon pages
}
WORD_SOURCES = {
    "matan_he_words",
    "iiit_hw_words_hi",
    "indic_hw_wild_hi",
    "pl_forensic",
    "starwiz_ko",
}
DROP_SOURCES = {
    "kmnist_ja": "single 28 px classical (kuzushiji) characters",
    "he_chars": "single characters",
    "el_lines": "printed text, partly Latin",
    "augmented_format": "derived from other sources; augmentation runs online",
    "augmented_synth": "derived; augmentation runs online",
    "de_fhswf_lines": "duplicate of de_lines",
    "ar_khatt_lines": "duplicate of khatt_lines",
    "hi_lines": "printed text",
    "ko_notes": "partly printed forms, 9 images",
    "pl_pages": "Russian-language records (Cyrillic) labelled pl",
    "ru_hw_pages": "duplicate of hwr200_ru (same photos)",
    "th_hw_textdisjoint": "subset of thai_lines",
    "pt_hist_pages": "untranscribed auto-segmented crops replaced by pt_hist_lines (ALTO XML)",
}
# downloaded but never merged into the manifest
EXTRA_ROW_FILES = (
    "ru_hw_pages",
    "pl_pages",
    "hi_lines",
    "aida_fi",  # scripts/add_line_sets.py
    "haczech_cs",
    "lam_it",
    "pl_forensic",
    "cenatav_es",
    "starwiz_ko",
    "icdar13_el",
    "tohoku_ja",
    "firemaker_nl",
    "tb_it",
)


# ---------------------------------------------------------------- cleaning


def _gray_dark_ink(img: np.ndarray) -> np.ndarray:
    """Grayscale where ink is dark (light-on-dark images are inverted)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return 255 - g if np.median(g) < 100 else g


def fill_mask(img: np.ndarray, max_share: float = 0.6) -> np.ndarray:
    """Bool mask of the constant fill around a polygon-masked crop.

    Fill = near-black or near-white pixels (all channels, JPEG-tolerant) connected to
    the image border. Each polarity is checked against ``max_share`` separately so
    a white scan with black polygon corners drops the white paper (> max_share)
    while still masking out the black polygon corners.
    """
    lo = (img <= 20).all(2) if img.ndim == 3 else img <= 20
    hi = (img >= 232).all(2) if img.ndim == 3 else img >= 232
    out = np.zeros(img.shape[:2], bool)
    for pure in (lo, hi):
        n, lab = cv2.connectedComponents(pure.astype(np.uint8), connectivity=4)
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        border = border[border > 0]
        if len(border):
            comp = np.isin(lab, border)
            if comp.mean() <= max_share:
                out |= comp
    if not out.any() or out.mean() > max_share:
        return np.zeros_like(out)
    return cv2.dilate(out.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def ink_mask(img: np.ndarray, ignore: np.ndarray | None = None) -> np.ndarray:
    """Bool mask of ink: locally darker than the paper, specks removed."""
    g = _gray_dark_ink(img)
    block = max(15, (min(g.shape[:2]) // 2) | 1)
    ink = (
        cv2.adaptiveThreshold(
            g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 12
        )
        > 0
    )
    if ignore is not None:
        ink &= ~cv2.dilate(ignore.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    min_area = max(4, int(1e-4 * ink.size))
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def clean_crop(
    img: np.ndarray, height: int = LINE_HEIGHT, core: tuple[int, int] | None = None
) -> np.ndarray | None:
    """Fill-free, ink-trimmed crop scaled to ``height`` px, or None when implausible.

    ``core`` = (top, bottom) rows of the line itself inside a padded crop: ink
    whose vertical centre lies outside that band belongs to the neighbouring
    lines (their descenders and ascenders) and is painted over with paper.
    """
    if img is None or min(img.shape[:2]) < 8:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    fill = fill_mask(img)
    ink = ink_mask(img, ignore=fill)
    if core is not None:
        n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        centre = st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT] / 2
        foreign = (centre < core[0]) | (centre > core[1])
        foreign[0] = False
        other = foreign[lab]
        fill = fill | cv2.dilate(other.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ink &= ~other
    if fill.any():
        paper = ~fill & ~ink
        if paper.sum() < 50:
            return None
        rng = np.random.default_rng(0)
        med = np.median(img[paper], axis=0)
        std = img[paper].std(axis=0).clip(1, 12)
        noise = rng.normal(med, std, (int(fill.sum()), 3))
        img = img.copy()
        img[fill] = noise.clip(0, 255).astype(np.uint8)
    share = ink.mean()
    if not 0.003 <= share <= 0.5:
        return None
    ys, xs = np.nonzero(ink)
    y0, y1 = np.percentile(ys, [0.5, 99.5]).astype(int)
    x0, x1 = np.percentile(xs, [0.2, 99.8]).astype(int)
    pad = max(2, int(0.12 * (y1 - y0)))
    h, w = img.shape[:2]
    crop = img[max(0, y0 - pad) : min(h, y1 + pad + 1), max(0, x0 - pad) : min(w, x1 + pad + 1)]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return None
    s = height / crop.shape[0]
    nw = min(MAX_WIDTH, max(8, round(crop.shape[1] * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(crop, (nw, height), interpolation=interp)


# ---------------------------------------------------------------- pages


def page_line_boxes(polys, max_lines: int = MAX_LINES_PER_PAGE) -> list[tuple[int, int, int, int]]:
    """Axis-aligned (x0, y0, x1, y1) boxes of the line-shaped detections.

    Keeps boxes at least 3x wider than tall and between 0.5x and 1.6x the median
    box height: drops table cells, digits and stray marks, and blocks of merged
    lines. Of those, the widest win.
    """
    boxes = []
    for p in polys:
        p = np.asarray(p, np.float32).reshape(-1, 2)
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        boxes.append((int(x0), int(y0), int(x1), int(y1)))
    if not boxes:
        return []
    med_h = float(np.median([b[3] - b[1] for b in boxes]))
    keep = [
        b
        for b in boxes
        if (b[2] - b[0]) >= 3 * (b[3] - b[1]) and 0.5 * med_h <= (b[3] - b[1]) <= 1.6 * med_h
    ]
    keep.sort(key=lambda b: b[2] - b[0], reverse=True)
    return sorted(keep[:max_lines], key=lambda b: (b[1], b[0]))


_DET = None


def _init_det(model: str, threads: int) -> None:
    global _DET
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    from paddleocr import TextDetection

    _DET = TextDetection(model_name=model, device="cpu", enable_mkldnn=False, cpu_threads=threads)


def _page_job(row: dict) -> list[tuple[dict, np.ndarray]]:
    img = cv2.imread(str(PROCESSED_DIR / row["image"]), cv2.IMREAD_COLOR)
    if img is None:
        return []
    # detect on a <= 2500 px copy: enough for line boxes, much faster than full res
    s = min(1.0, 2500 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    polys = _DET.predict(small, batch_size=1)[0]["dt_polys"]
    out = []
    h, w = img.shape[:2]
    for i, (x0, y0, x1, y1) in enumerate(page_line_boxes(polys)):
        x0, y0, x1, y1 = (round(v / s) for v in (x0, y0, x1, y1))
        pad = int(0.25 * (y1 - y0))
        top = max(0, y0 - pad)
        crop = img[top : min(h, y1 + pad), max(0, x0 - pad) : min(w, x1 + pad)]
        line = clean_crop(crop, core=(y0 - top, y1 - top))
        if line is not None:
            out.append(({"box": [x0, y0, x1, y1], "n": i}, line))
    return out


def _line_job(row: dict) -> list[tuple[dict, np.ndarray]]:
    line = clean_crop(load_row_image(row, PROCESSED_DIR))
    return [] if line is None else [({"n": 0}, line)]


# ---------------------------------------------------------------- driver


def load_rows() -> dict[str, list[dict]]:
    """Manifest rows plus the extra row files, grouped by source, with their split."""
    split_of = {}
    for name in ("train", "val", "test", "holdout"):
        for line in open(PROCESSED_DIR / "splits" / f"{name}.jsonl", encoding="utf-8"):
            split_of[json.loads(line)["id"]] = name
    by_src: dict[str, list[dict]] = defaultdict(list)
    files = [MANIFEST_PATH] + [ROWS_DIR / f"{f}.jsonl" for f in EXTRA_ROW_FILES]
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if f != MANIFEST_PATH and r["source"] not in EXTRA_ROW_FILES:
                continue
            r["split"] = split_of.get(r["id"], "unassigned")
            by_src[r["source"]].append(r)
    return by_src


def kind_of(source: str) -> str:
    if source in DROP_SOURCES:
        return "drop"
    if source in PAGE_SOURCES:
        return "page"
    return "word" if source in WORD_SOURCES else "line"


def build_source(src: str, rows: list[dict], pool, out_dir: Path) -> dict:
    kind = kind_of(src)
    job = _page_job if kind == "page" else _line_job
    img_dir = out_dir / "images" / src
    img_dir.mkdir(parents=True, exist_ok=True)
    out_rows, n_in, t0 = [], 0, time.time()
    for row, results in zip(rows, pool.imap(job, rows, chunksize=4)):
        n_in += 1
        for meta, line in results:
            lid = f"{row['id']}#{meta['n']}"
            rel = f"images/{src}/{lid.split(':', 1)[1].replace('#', '_')}.jpg"
            cv2.imwrite(str(out_dir / rel), line, [cv2.IMWRITE_JPEG_QUALITY, 92])
            out_rows.append(
                {
                    "id": lid,
                    "parent_id": row.get("parent_id", row["id"]),  # page of a line source
                    "source": src,
                    "language": row["language"],
                    "split": row["split"],
                    "kind": "word" if kind == "word" else "line",
                    "image": rel,
                    "text": row.get("text") if job is _line_job else None,
                    "box": meta.get("box"),
                    "width": line.shape[1],
                    "height": line.shape[0],
                }
            )
    tmp = out_dir / "rows" / f"{src}.jsonl.tmp"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(tmp.with_suffix(""))  # a finished source is never redone
    return {
        "source": src,
        "kind": kind,
        "in": n_in,
        "out": len(out_rows),
        "secs": round(time.time() - t0, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--sources", nargs="*", help="only these sources (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="rows per source (quick look)")
    ap.add_argument(
        "--max-pages", type=int, default=1000, help="pages per page source (~25 lines each)"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--cpu-workers", type=int, default=None, help="line cleaning (default: half the CPUs)"
    )
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per detector worker")
    ap.add_argument("--det-model", default="PP-OCRv5_server_det")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    by_src = load_rows()
    rng = np.random.default_rng(0)
    todo = sorted(s for s in by_src if not args.sources or s in args.sources)
    with (
        Pool(
            args.workers, initializer=_init_det, initargs=(args.det_model, args.threads)
        ) as det_pool,
        Pool(args.cpu_workers or max(args.workers, os.cpu_count() // 2)) as cpu_pool,
    ):
        for src in todo:
            if kind_of(src) == "drop":
                print(json.dumps({"source": src, "dropped": DROP_SOURCES[src]}), flush=True)
                continue
            if (out_dir / "rows" / f"{src}.jsonl").exists():
                print(json.dumps({"source": src, "skipped": "already built"}), flush=True)
                continue
            rows = by_src[src]
            if kind_of(src) == "page":  # one row per image; detection is the slow part
                rows = list({r["image"]: r for r in reversed(rows)}.values())
                rows = [rows[i] for i in sorted(rng.permutation(len(rows))[: args.max_pages])]
            if args.limit:
                rows = [rows[i] for i in rng.permutation(len(rows))[: args.limit]]
            pool = det_pool if kind_of(src) == "page" else cpu_pool
            print(json.dumps(build_source(src, rows, pool, out_dir)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
