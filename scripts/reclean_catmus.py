"""Re-clean ``catmus_modern_hw`` and ``da_diem`` holdout rows in ``data/lines_v2``.

* ``catmus_modern_hw``: re-run ``clean_crop`` with the fixed per-polarity
  ``fill_mask`` (removes black polygon triangles on white scans) and drop
  ALL-CAPS museum painter/catalogue cards (e.g. 'GIOVANNI DA BOLOGNA').
* ``da_diem``: drop merged multi-line crops (2-3 stacked lines cut as one box
  by PP-OCRv5) using aspect ratio + vertical ink-projection peak count.

Does NOT touch existing ``data/eval_v2`` PNGs (safe while v8 runs).
"""

from __future__ import annotations

import json
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

from lr_model.data.lines import OUT_DIR, clean_crop, ink_mask


def is_all_caps_catalogue_label(text: str | None) -> bool:
    """True for museum painter/catalogue labels written in ALL CAPS (e.g. 'GIOVANNI DA BOLOGNA')."""
    if not text:
        return False
    letters = [ch for ch in text if ch.isalpha()]
    return len(letters) >= 6 and sum(ch.isupper() for ch in letters) / len(letters) >= 0.85


def is_single_line_crop(img: np.ndarray) -> bool:
    """True if vertical ink projection has a single dominant text band (not 2-3 merged lines)."""
    ink = ink_mask(img)
    prof = ink.mean(axis=1).astype(np.float32)
    if prof.max() < 0.02:
        return False
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 15), 0).ravel()
    # Count distinct bands above 35% of peak height
    above = prof >= 0.35 * prof.max()
    bands = int(np.sum(above[1:] & ~above[:-1])) + int(above[0])
    # Also require central 60% of height to hold at least 65% of the ink
    h = len(prof)
    center_share = float(prof[int(0.2 * h) : int(0.8 * h)].sum() / max(prof.sum(), 1e-6))
    return bands == 1 and center_share >= 0.65


def _reclean_catmus_one(row: dict) -> dict | None:
    if is_all_caps_catalogue_label(row.get("text")):
        return None
    p = OUT_DIR / row["image"]
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    cleaned = clean_crop(im)
    if cleaned is None:
        return None
    cv2.imwrite(str(p), cleaned, [cv2.IMWRITE_JPEG_QUALITY, 92])
    row["width"], row["height"] = cleaned.shape[1], cleaned.shape[0]
    return row


def _filter_da_diem_one(args: tuple[dict, float]) -> dict | None:
    row, bh_ratio = args
    if bh_ratio > 1.25:
        return None
    if row.get("width", 0) < 7.0 * max(row.get("height", 1), 1):
        return None
    p = OUT_DIR / row["image"]
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None or not is_single_line_crop(im):
        return None
    return row


def reclean_catmus() -> dict:
    rows_path = OUT_DIR / "rows" / "catmus_modern_hw.jsonl"
    rows = [json.loads(line) for line in rows_path.open(encoding="utf-8")]
    with Pool(16) as pool:
        kept = [r for r in pool.imap(_reclean_catmus_one, rows, chunksize=32) if r is not None]
    tmp = rows_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(rows_path)
    return {"source": "catmus_modern_hw", "before": len(rows), "after": len(kept)}


def reclean_da_diem() -> dict:
    rows_path = OUT_DIR / "rows" / "da_diem.jsonl"
    rows = [json.loads(line) for line in rows_path.open(encoding="utf-8")]
    by_page: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.get("box"):
            by_page[r["parent_id"]].append(r["box"][3] - r["box"][1])
    med_h = {pid: float(np.median(hs)) for pid, hs in by_page.items()}
    jobs = []
    for r in rows:
        bh = (r["box"][3] - r["box"][1]) if r.get("box") else 0.0
        ratio = bh / max(med_h.get(r["parent_id"], 1.0), 1.0)
        jobs.append((r, ratio))
    with Pool(16) as pool:
        kept = [r for r in pool.imap(_filter_da_diem_one, jobs, chunksize=32) if r is not None]
    tmp = rows_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(rows_path)
    return {"source": "da_diem", "before": len(rows), "after": len(kept)}


def main() -> int:
    print(json.dumps(reclean_catmus()), flush=True)
    print(json.dumps(reclean_da_diem()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
