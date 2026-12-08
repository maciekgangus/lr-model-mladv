"""Extra handwriting sources for ``data/lines_v2``, added after the first build.

* ``bressay_pt``: BRESSAY (ICDAR 2024), modern Brazilian Portuguese essays, one
  writer per essay, already cut into lines with transcriptions. The only real
  Portuguese before it was 16th-19th century pages, so "pt" meant "old paper".
  Its own page-level partition becomes train/val/test. Non-commercial research
  and teaching use only (README of the dataset).
* ``ko_strokes``: Korean Handwriting Strokes (hangul.ink, CC BY-SA 4.0), online
  pen strokes of one writer, drawn here as ink lines with a random pen width.
  Split by sentence; capped, since one hand must not become "the Korean style".

Both go through :func:`lr_model.data.lines.clean_crop` like every other line.
Downloads live with the other raw data in ``data/raw/<source>`` (the shared raw
directory; see the commands in each builder).

    .venv/bin/python -m lr_model.data.extra_sources
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from lr_model.data.build_manifest import REPO_ROOT
from lr_model.data.lines import OUT_DIR, clean_crop

RAW = REPO_ROOT / "data" / "raw"
KO_STROKES_CAP = 4000
# BRESSAY markup: unreadable spans, crossed-out text, super/subscript wrappers
_BRESSAY_MARKUP = re.compile(r"(##|\$\$)?(@@\?\?\?@@|--xxx--)(##|\$\$)?|##|\$\$|--")
_SPLITS = {"training": "train", "validation": "val", "test": "test"}


def bressay_text(raw: str) -> str:
    return " ".join(_BRESSAY_MARKUP.sub(" ", raw).split())


def _bressay_job(args: tuple[str, str, str]) -> dict | None:
    """Clean one BRESSAY line (png path, page id, split) into a lines_v2 row."""
    png, page, split = args
    line = clean_crop(cv2.imread(png, cv2.IMREAD_COLOR))
    if line is None:
        return None
    stem = Path(png).stem
    rel = f"images/bressay_pt/{stem}.jpg"
    cv2.imwrite(str(OUT_DIR / rel), line, [cv2.IMWRITE_JPEG_QUALITY, 92])
    txt = Path(png).with_suffix(".txt")
    text = bressay_text(txt.read_text(encoding="utf-8")) if txt.exists() else None
    return {
        "id": f"bressay_pt:{stem}#0",
        "parent_id": f"bressay_pt:{page}",
        "source": "bressay_pt",
        "language": "pt",
        "split": split,
        "kind": "line",
        "image": rel,
        "text": text,
        "box": None,
        "width": line.shape[1],
        "height": line.shape[0],
    }


def bressay(workers: int) -> list[dict]:
    """``aria2c -x16 .../marcosrezende/bressay/resolve/main/bressay.zip`` into data/raw/bressay_pt,
    then ``unzip bressay.zip 'bressay/sets/*' 'bressay/data/lines/*'`` there."""
    root = RAW / "bressay_pt" / "bressay"
    jobs = []
    for name, split in _SPLITS.items():
        for page in (root / "sets" / f"{name}.txt").read_text().split():
            jobs += [
                (str(p), page, split)
                for p in sorted((root / "data" / "lines" / page).glob("*.png"))
            ]
    (OUT_DIR / "images" / "bressay_pt").mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        return [r for r in pool.imap(_bressay_job, jobs, chunksize=32) if r]


def draw_strokes(strokes: list[dict], rng: np.random.Generator) -> np.ndarray | None:
    """Pen strokes (paper units) drawn as dark ink on white, ~96 px per line height.

    None for a recording that is not one line (taller than 3 lines or wider than
    120 units): its strokes are spread over the page and would draw a huge image.
    """
    xs = np.concatenate([s["x"] for s in strokes])
    ys = np.concatenate([s["y"] for s in strokes])
    if np.ptp(ys) > 7.5 or np.ptp(xs) > 120:
        return None
    scale = rng.uniform(30, 45)  # px per unit; a written line is ~2.5 units tall
    pad = 10
    w = int((xs.max() - xs.min()) * scale) + 2 * pad
    h = int((ys.max() - ys.min()) * scale) + 2 * pad
    img = np.full((h, w, 3), 255, np.uint8)
    pen = int(rng.integers(2, 5))
    for s in strokes:
        pts = np.stack(
            [
                (np.asarray(s["x"]) - xs.min()) * scale + pad,
                (np.asarray(s["y"]) - ys.min()) * scale + pad,
            ],
            1,
        )
        cv2.polylines(img, [np.round(pts).astype(np.int32)], False, (25, 25, 25), pen, cv2.LINE_AA)
    return img


def ko_strokes(seed: int = 0) -> list[dict]:
    """``data/raw/ko_strokes/recordings.jsonl.gz``: ``data/recordings.parquet`` of
    jbaudanza/korean-handwriting-strokes converted to JSONL (id, sentence_id, text, strokes x/y)."""
    rng = np.random.default_rng(seed)
    recs = [
        json.loads(line)
        for line in gzip.open(RAW / "ko_strokes" / "recordings.jsonl.gz", "rt", encoding="utf-8")
    ]
    recs = [recs[i] for i in rng.permutation(len(recs))[:KO_STROKES_CAP]]
    (OUT_DIR / "images" / "ko_strokes").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in recs:
        if not r["strokes"]:
            continue
        drawn = draw_strokes(r["strokes"], rng)
        line = clean_crop(drawn) if drawn is not None else None
        if line is None:
            continue
        h = int(hashlib.sha1(str(r["sentence_id"]).encode()).hexdigest()[:8], 16) / 2**32
        split = "train" if h < 0.85 else "val" if h < 0.9 else "test"
        rel = f"images/ko_strokes/{r['id']}.jpg"
        cv2.imwrite(str(OUT_DIR / rel), line, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(
            {
                "id": f"ko_strokes:{r['id']}#0",
                "parent_id": f"ko_strokes:{r['sentence_id']}",
                "source": "ko_strokes",
                "language": "ko",
                "split": split,
                "kind": "line",
                "image": rel,
                "text": r["text"],
                "box": None,
                "width": line.shape[1],
                "height": line.shape[0],
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*", default=None, help="bressay_pt and/or ko_strokes")
    args = ap.parse_args(argv)
    for name, build in (("bressay_pt", lambda: bressay(args.workers)), ("ko_strokes", ko_strokes)):
        if args.only and name not in args.only:
            continue
        rows = build()
        with (OUT_DIR / "rows" / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(json.dumps({"source": name, "rows": len(rows)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
