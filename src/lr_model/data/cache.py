"""One-time preprocessing cache: every split row -> ``size`` x ``size`` JPEG.

Decoding full-resolution pages (docatlas, HWR200, synthdog...) on every epoch
starves the GPU; the cache moves that cost to a single parallel pass.
The dataset falls back to on-the-fly preprocessing for rows without a cache
entry, so the cache is an optimisation, never a requirement.

Run: ``uv run python -m lr_model.data.cache --config configs/example.yaml``
(or ``make cache``). Idempotent — existing files are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import yaml

from lr_model.data.build_manifest import PROCESSED_DIR
from lr_model.data.preprocess import preprocess_row

CACHE_ROOT = PROCESSED_DIR / "cache"
JPEG_QUALITY = 93


def cache_dir_for(size: int, page_mode: str = "full", root: Path = CACHE_ROOT) -> Path:
    """Cache directory for one preprocessing setting (``s384``, ``s384_block``)."""
    return root / (f"s{size}" if page_mode == "full" else f"s{size}_{page_mode}")


def cache_path(row: dict, cache_dir: Path) -> Path:
    h = hashlib.sha1(row["id"].encode("utf-8")).hexdigest()
    return cache_dir / h[:2] / f"{h}.jpg"


def _work(args: tuple[dict, str, int, str]) -> int:
    row, cache_dir, size, page_mode = args
    out = cache_path(row, Path(cache_dir))
    if out.exists():
        return 0
    img = preprocess_row(row, PROCESSED_DIR, size, page_mode)
    if img is None:
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.jpg")
    cv2.imwrite(
        str(tmp), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )
    os.replace(tmp, out)
    return 1


def build_cache(
    rows: list[dict], size: int, workers: int | None = None, page_mode: str = "full"
) -> dict:
    cache_dir = cache_dir_for(size, page_mode)
    cache_dir.mkdir(parents=True, exist_ok=True)
    workers = workers or os.cpu_count() or 4
    counts = {"skipped": 0, "written": 0, "unreadable": 0}
    names = {0: "skipped", 1: "written", 2: "unreadable"}
    t0 = time.time()
    with Pool(workers) as pool:
        it = pool.imap_unordered(
            _work, ((r, str(cache_dir), size, page_mode) for r in rows), chunksize=64
        )
        for i, code in enumerate(it, 1):
            counts[names[code]] += 1
            if i % 10000 == 0:
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(rows)} ({rate:.0f} img/s) {counts}", flush=True)
    counts["secs"] = round(time.time() - t0, 1)
    return counts


def main(argv: list[str] | None = None) -> int:
    from lr_model.data.dataset import load_split

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/example.yaml")
    ap.add_argument("--size", type=int, default=None, help="override data.image_size")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    data = cfg.get("data", {})
    size = args.size or data.get("image_size", 384)
    page_mode = data.get("page_mode", "full")
    splits_dir = Path(data.get("splits_dir", "data/processed/splits"))
    if not splits_dir.is_absolute():
        splits_dir = PROCESSED_DIR.parents[1] / splits_dir
    rows: list[dict] = []
    for name in args.splits.split(","):
        p = splits_dir / f"{name}.jsonl"
        if p.exists():
            rows.extend(load_split(p))
    print(f"caching {len(rows)} rows at {size}px -> {cache_dir_for(size, page_mode)}")
    print(build_cache(rows, size, args.workers, page_mode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
