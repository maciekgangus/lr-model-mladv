#!/usr/bin/env python3
"""Generate format-mixing augmentation rows (see ``lr_model.augment.formats``).

Parents come ONLY from ``data/processed/splits/train.jsonl`` (never val / test
/ holdout), so no derived image can leak an evaluation image into training.
Writes images to ``data/processed/images/augmented_format/<lang>/`` and rows
(``source="augmented_format"``, train-only, with ``parent_id``) to
``data/processed/rows/augmented_format.jsonl``; then re-run ``make data`` and
the same ``splits`` command (val/test/holdout membership is unchanged).

    .venv/bin/python scripts/run_format_aug.py --per-lang 3000 --workers 16
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lr_model.augment.formats import (  # noqa: E402
    CHAR_MAX_SIDE,
    compose_line,
    has_ink,
    image_kind,
    lowres,
    make_variant,
)
from lr_model.data.build_manifest import PROCESSED_DIR  # noqa: E402
from lr_model.data.preprocess import load_row_image  # noqa: E402
from lr_model.data.splits import is_train_only_source  # noqa: E402

SOURCE = "augmented_format"
OUT_IMG = PROCESSED_DIR / "images" / SOURCE
OUT_ROWS = PROCESSED_DIR / "rows" / f"{SOURCE}.jsonl"


def is_char_row(row: dict) -> bool:
    """Isolated-character row, judged from manifest metadata (no image decode)."""
    w, h = row.get("width", 0), row.get("height", 0)
    return not row.get("boxes") and max(w, h) <= CHAR_MAX_SIDE and 0.5 <= w / max(h, 1) <= 2


def find_char_sources(rows: list[dict], min_frac: float = 0.5) -> set[str]:
    """Sources where at least ``min_frac`` of the rows are isolated characters."""
    total: Counter[str] = Counter(r["source"] for r in rows)
    chars: Counter[str] = Counter(r["source"] for r in rows if is_char_row(r))
    return {s for s, n in total.items() if chars[s] / n >= min_frac}


def _save(img: np.ndarray, lang: str, rid: str) -> tuple[str, int, int]:
    rel = Path("images") / SOURCE / lang / f"{rid}.jpg"
    (PROCESSED_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PROCESSED_DIR / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return str(rel), img.shape[1], img.shape[0]


def _row(rid, lang, rel, w, h, parents, kind) -> dict:
    return {
        "id": rid,
        "source": SOURCE,
        "language": lang,
        "image": rel,
        "text": None,
        "boxes": None,
        "width": w,
        "height": h,
        "parent_id": parents,
        "aug": kind,
    }


def variant_task(args: tuple[dict, int]) -> dict | None:
    """Derive one word / glyph / block variant from a line or page parent."""
    row, seed = args
    rng = np.random.default_rng(seed)
    img = load_row_image(row, PROCESSED_DIR)
    if img is None:
        return None
    res = make_variant(img, image_kind(img), rng)
    if res is None:
        return None
    kind, out = res
    rid = f"augfmt-{seed}"
    rel, w, h = _save(out, row["language"], rid)
    return _row(rid, row["language"], rel, w, h, [row["id"]], kind)


def compose_task(args: tuple[list[dict], int]) -> dict | None:
    """Assemble one line from several isolated-character parents of one language."""
    rows, seed = args
    rng = np.random.default_rng(seed)
    chars = [load_row_image(r, PROCESSED_DIR) for r in rows]
    chars = [c for c in chars if c is not None]
    if len(chars) < 3:
        return None
    out = compose_line(chars, rng)
    kind = "compose"
    if rng.random() < 0.3:
        kind, out = "compose+lowres", lowres(out, rng)
    if not has_ink(out):
        return None
    lang = rows[0]["language"]
    rid = f"augfmt-{seed}"
    rel, w, h = _save(out, lang, rid)
    return _row(rid, lang, rel, w, h, [r["id"] for r in rows], kind)


def build_tasks(train_rows: list[dict], per_lang: int, seed: int):
    """Per language: variant tasks over line/page parents + compose tasks over char parents."""
    rng = np.random.default_rng(seed)
    real = [r for r in train_rows if not is_train_only_source(r["source"])]
    char_sources = find_char_sources(real)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in real:
        by_lang[r["language"]].append(r)
    variant, compose = [], []
    next_seed = seed * 10_000_000
    for lang in sorted(by_lang):
        rows = by_lang[lang]
        chars = [r for r in rows if r["source"] in char_sources]
        others = [r for r in rows if r["source"] not in char_sources]
        n_compose = round(per_lang * len(chars) / len(rows))
        n_variant = per_lang - n_compose
        for i in rng.integers(0, len(others), n_variant) if n_variant else []:
            next_seed += 1
            variant.append((others[i], next_seed))
        for _ in range(n_compose):
            k = int(rng.integers(4, 11))
            idx = rng.integers(0, len(chars), k)
            next_seed += 1
            compose.append(([chars[j] for j in idx], next_seed))
    return variant, compose


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default=str(PROCESSED_DIR / "splits" / "train.jsonl"))
    ap.add_argument("--per-lang", type=int, default=3000, help="attempts per language")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    with open(args.train, encoding="utf-8") as fh:
        train_rows = [json.loads(line) for line in fh if line.strip()]
    variant, compose = build_tasks(train_rows, args.per_lang, args.seed)
    print(f"tasks: {len(variant)} variant + {len(compose)} compose from {len(train_rows)} train")
    out: list[dict] = []
    with Pool(args.workers) as pool:
        for fn, tasks in ((variant_task, variant), (compose_task, compose)):
            for r in pool.imap_unordered(fn, tasks, chunksize=32):
                if r is not None:
                    out.append(r)
    out.sort(key=lambda r: r["id"])
    OUT_ROWS.parent.mkdir(parents=True, exist_ok=True)
    with OUT_ROWS.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    per = Counter((r["language"], r["aug"].split("+")[0]) for r in out)
    langs = sorted({lang for lang, _ in per})
    for lang in langs:
        print(lang, {k: v for (lg, k), v in sorted(per.items()) if lg == lang})
    print(f"wrote {len(out)} rows -> {OUT_ROWS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
