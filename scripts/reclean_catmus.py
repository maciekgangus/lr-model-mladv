"""Re-clean ``catmus_modern_hw`` lines with the fixed ``fill_mask`` and drop ALL-CAPS catalogue cards.

Run AFTER any active eval on ``eval_v2`` finishes, then rebuild ``splits_v4`` and ``eval_v2``:

    PYTHONPATH=src .venv/bin/python scripts/reclean_catmus.py
    PYTHONPATH=src .venv/bin/python -m lr_model.data.lines_splits --out data/lines_v2/splits_v4
    PYTHONPATH=src .venv/bin/python scripts/build_eval_set.py --config configs/v9A_banger_real.yaml --out data/eval_v2
"""

from __future__ import annotations

import json
from multiprocessing import Pool

import cv2

from lr_model.data.lines import OUT_DIR, clean_crop


def is_all_caps_catalogue_label(text: str | None) -> bool:
    """True for museum painter/catalogue labels written in ALL CAPS (e.g. 'GIOVANNI DA BOLOGNA')."""
    if not text:
        return False
    letters = [ch for ch in text if ch.isalpha()]
    return len(letters) >= 6 and sum(ch.isupper() for ch in letters) / len(letters) >= 0.85


def _reclean_one(row: dict) -> dict | None:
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


def main() -> int:
    rows_path = OUT_DIR / "rows" / "catmus_modern_hw.jsonl"
    rows = [json.loads(line) for line in rows_path.open(encoding="utf-8")]
    with Pool(16) as pool:
        kept = [r for r in pool.imap(_reclean_one, rows, chunksize=32) if r is not None]
    tmp = rows_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(rows_path)
    print(json.dumps({"source": "catmus_modern_hw", "before": len(rows), "after": len(kept)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
