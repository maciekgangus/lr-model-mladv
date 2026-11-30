"""Train/val/test split builder.

Rules:
- split **per source** so no dataset leaks between train and test;
- sources that are in-the-wild test sets (ICDAR/COCO-Text/Total-Text/...) go
  **entirely to test**;
- stratified per language inside each source; optional per-language cap in
  train for class balancing;
- deterministic (seeded).

Run: ``uv run python -m lr_model.data.splits`` (writes
``data/processed/splits/{train,val,test}.jsonl`` + ``splits_report.json``).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from lr_model.data.build_manifest import MANIFEST_PATH, PROCESSED_DIR, TARGET_LANGS

SPLITS_DIR = PROCESSED_DIR / "splits"

# Sources that are in-the-wild benchmarks -> test-only (never trained on).
TEST_SOURCE_HINTS = (
    "icdar2015",
    "cocotext",
    "total_text",
    "hiertext",
    "textocr",
    "evarest",
    "mlt",
    "rects",
    "svt",
)

# Synthetic rows derived from other images -> train-only (never val/test).
TRAIN_ONLY_SOURCES = ("augmented",)

SPLIT_NAMES = ("train", "val", "test")


def load_manifest(path: str | Path = MANIFEST_PATH) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_test_source(source: str) -> bool:
    s = source.lower()
    return any(h in s for h in TEST_SOURCE_HINTS)


def is_train_only_source(source: str) -> bool:
    return source.lower() in TRAIN_ONLY_SOURCES


def build_splits(
    rows: list[dict],
    val_ratio: float = 0.05,
    test_ratio: float = 0.10,
    seed: int = 42,
    max_per_lang_train: int | None = None,
) -> dict[str, list[dict]]:
    """Return {"train": [...], "val": [...], "test": [...]}.

    Per source: test-source rows all go to test; train-only sources
    (augmentation output) all go to train; other rows are grouped by
    ``image`` (word-level rows share one page image — a page must never be
    split across train/test), groups are shuffled (seeded) and cut into
    val/test by ratio, the rest is train. Then train is capped per language
    (random, seeded) if ``max_per_lang_train`` is set.
    """
    rng = random.Random(seed)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)

    splits: dict[str, list[dict]] = {k: [] for k in SPLIT_NAMES}
    for source, srows in sorted(by_source.items()):
        if is_test_source(source):
            splits["test"].extend(srows)
            continue
        if is_train_only_source(source):
            splits["train"].extend(srows)
            continue
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in srows:
            groups[r.get("image") or r["id"]].append(r)
        keys = sorted(groups)
        rng.shuffle(keys)
        n_rows = len(srows)
        target_test, target_val = int(n_rows * test_ratio), int(n_rows * val_ratio)
        n_test = n_val = 0
        for k in keys:
            g = groups[k]
            if n_test < target_test:
                splits["test"].extend(g)
                n_test += len(g)
            elif n_val < target_val:
                splits["val"].extend(g)
                n_val += len(g)
            else:
                splits["train"].extend(g)

    if max_per_lang_train:
        per_lang: dict[str, list[dict]] = defaultdict(list)
        for r in splits["train"]:
            per_lang[r["language"]].append(r)
        capped: list[dict] = []
        for lang, lrows in per_lang.items():
            if len(lrows) > max_per_lang_train:
                rng.shuffle(lrows)
                lrows = lrows[:max_per_lang_train]
            capped.extend(lrows)
        splits["train"] = capped

    for k in SPLIT_NAMES:
        rng.shuffle(splits[k])
    return splits


def split_report(splits: dict[str, list[dict]]) -> dict:
    rep: dict = {}
    for name, rows in splits.items():
        per_lang = Counter(r["language"] for r in rows)
        per_source = Counter(r["source"] for r in rows)
        rep[name] = {
            "rows": len(rows),
            "per_language": dict(sorted(per_lang.items())),
            "per_source": dict(sorted(per_source.items())),
            "missing_languages": [lang for lang in TARGET_LANGS if lang not in per_lang],
        }
    return rep


def write_splits(splits: dict[str, list[dict]], out_dir: str | Path = SPLITS_DIR) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = split_report(splits)
    for name, rows in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "splits_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--out-dir", default=str(SPLITS_DIR))
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--test-ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-lang-train", type=int, default=None)
    args = ap.parse_args(argv)

    rows = load_manifest(args.manifest)
    splits = build_splits(
        rows,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        max_per_lang_train=args.max_per_lang_train,
    )
    report = write_splits(splits, args.out_dir)
    for name in SPLIT_NAMES:
        r = report[name]
        n_src = len(r["per_source"])
        print(f"{name}: {r['rows']} rows, {n_src} sources, missing: {r['missing_languages']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
