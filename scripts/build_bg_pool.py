#!/usr/bin/env python3
"""Build the shared background pool for :mod:`lr_model.augment.bgswap`.

Samples up to ``--per-source`` training images from *every* source of the
train split (augmented rows excluded, holdout never read), removes the text
with :func:`lr_model.augment.inpaint.estimate_background` and writes the
backgrounds to ``data/processed/backgrounds/<source>-<n>.jpg``. Mixing
backgrounds of all sources is the point: after the swap, paper/scanner/camera
look no longer goes with one language.

    .venv/bin/python scripts/build_bg_pool.py --per-source 150 --workers 16
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lr_model.augment.inpaint import estimate_background  # noqa: E402
from lr_model.data.build_manifest import PROCESSED_DIR  # noqa: E402
from lr_model.data.preprocess import preprocess_row  # noqa: E402

OUT = PROCESSED_DIR / "backgrounds"


def _task(args: tuple[dict, str, int]) -> str | None:
    """Render one row, strip its text, save the background; returns the file name."""
    row, name, size = args
    img = preprocess_row(row, PROCESSED_DIR, size)
    if img is None:
        return None
    bg = estimate_background(img)
    cv2.imwrite(str(OUT / name), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default=str(PROCESSED_DIR / "splits" / "train.jsonl"))
    ap.add_argument("--per-source", type=int, default=150)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args(argv)

    by_src: dict[str, list[dict]] = defaultdict(list)
    with open(args.train, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if not r["source"].startswith("augmented"):
                by_src[r["source"]].append(r)
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.jpg"):
        old.unlink()
    tasks = []
    for src, rows in sorted(by_src.items()):
        for i, r in enumerate(rng.sample(rows, min(args.per_source, len(rows)))):
            tasks.append((r, f"{src}-{i:04d}.jpg", args.size))
    with Pool(args.workers) as pool:
        done = [n for n in pool.imap_unordered(_task, tasks, chunksize=16) if n]
    print(f"{len(done)} backgrounds from {len(by_src)} sources -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
