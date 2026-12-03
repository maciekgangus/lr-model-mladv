"""Train/val/test split builder.

Rules:
- split **per source** so no dataset leaks between train and test;
- sources that are in-the-wild test sets (ICDAR/COCO-Text/Total-Text/...) go
  **entirely to test**;
- stratified per language inside each source; optional per-language cap in
  train for class balancing;
- deterministic (seeded).

- optional ``--holdout-sources``: whole sources moved to a separate
  ``holdout`` split. With mostly one source per language, val/test are slices
  of the training sources and largely measure *dataset* identity; a source the
  model never saw (for a language it did see from another source) is the
  honest cross-source language-ID check.

Run: ``uv run python -m lr_model.data.splits`` (writes
``data/processed/splits/{train,val,test[,holdout]}.jsonl`` + ``splits_report.json``).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from lr_model.data.build_manifest import MANIFEST_PATH, PROCESSED_DIR, TARGET_LANGS

SPLITS_DIR = PROCESSED_DIR / "splits"

# Held-out in-the-wild benchmarks -> test-only (never trained on). Everything
# else (incl. COCO-Text / Total-Text / HierText / TextOCR scene text) is split
# normally per image, so the model actually trains on in-the-wild text too —
# without these in train we would be training on handwriting only.
TEST_SOURCE_HINTS = (
    "icdar2015",
    "evarest",
    "mlt",
    "rects",
    "svt",
)

# Synthetic rows derived from other images -> train-only (never val/test).
# Matched as a prefix: "augmented" (inpainting), "augmented_format", ...
TRAIN_ONLY_PREFIX = "augmented"

SPLIT_NAMES = ("train", "val", "test")
# Holdout rows whose transcription has fewer letters than this are not scored:
# catalogue labels, names and shelf marks ("FRA ANGELICO", "301. VIII. 1-16")
# carry no language. Rows without a transcription are kept.
HOLDOUT_MIN_LETTERS = 15


def has_language_content(row: dict, min_letters: int = HOLDOUT_MIN_LETTERS) -> bool:
    """True if the row has no transcription or one with >= ``min_letters`` letters."""
    text = row.get("text")
    return not text or sum(ch.isalpha() for ch in text) >= min_letters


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
    return source.lower().startswith(TRAIN_ONLY_PREFIX)


def build_splits(
    rows: list[dict],
    val_ratio: float = 0.05,
    test_ratio: float = 0.10,
    seed: int = 42,
    max_per_lang_train: int | None = None,
    holdout_sources: tuple[str, ...] | list[str] = (),
) -> dict[str, list[dict]]:
    """Return {"train": [...], "val": [...], "test": [...]} (+ "holdout" if requested).

    Sources named in ``holdout_sources`` go entirely to the ``holdout`` split.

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

    holdout = set(holdout_sources)
    unknown = holdout - by_source.keys()
    if unknown:
        raise ValueError(f"holdout sources not in manifest: {sorted(unknown)}")
    splits: dict[str, list[dict]] = {k: [] for k in SPLIT_NAMES}
    if holdout:
        splits["holdout"] = []
    for source, srows in sorted(by_source.items()):
        if source in holdout:
            splits["holdout"].extend(r for r in srows if has_language_content(r))
            continue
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

    # a derived row whose parent landed in val/test/holdout would leak that
    # image into train; keep derived rows only if every parent is a train row
    train_ids = {r["id"] for r in splits["train"] if not is_train_only_source(r["source"])}

    def _parents(r: dict) -> list[str]:
        pid = r.get("parent_id")
        return pid if isinstance(pid, list) else [pid] if pid else []

    splits["train"] = [
        r
        for r in splits["train"]
        if not is_train_only_source(r["source"]) or all(q in train_ids for q in _parents(r))
    ]

    if max_per_lang_train:
        # cap real rows only; derived (train-only) rows are added on top, so
        # adding augmentation never changes which real rows are kept
        per_lang: dict[str, list[dict]] = defaultdict(list)
        derived: list[dict] = []
        for r in splits["train"]:
            if is_train_only_source(r["source"]):
                derived.append(r)
            else:
                per_lang[r["language"]].append(r)
        capped: list[dict] = []
        for lang, lrows in per_lang.items():
            if len(lrows) > max_per_lang_train:
                rng.shuffle(lrows)
                lrows = lrows[:max_per_lang_train]
            capped.extend(lrows)
        splits["train"] = capped + derived

    for k in splits:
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
    ap.add_argument(
        "--holdout-sources",
        default="",
        help="comma-separated sources moved entirely to a separate 'holdout' split",
    )
    args = ap.parse_args(argv)

    rows = load_manifest(args.manifest)
    splits = build_splits(
        rows,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        max_per_lang_train=args.max_per_lang_train,
        holdout_sources=[s for s in args.holdout_sources.split(",") if s],
    )
    report = write_splits(splits, args.out_dir)
    for name in splits:
        r = report[name]
        n_src = len(r["per_source"])
        print(f"{name}: {r['rows']} rows, {n_src} sources, missing: {r['missing_languages']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
