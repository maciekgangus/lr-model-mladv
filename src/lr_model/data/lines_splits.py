"""Train/val/test/holdout splits of ``data/lines_v2`` -> ``data/lines_v2/splits``.

Every row already carries the split of the image it was cut from (holdout
sources stay holdout-only: any row from ``HOLDOUT_SOURCES`` that lacks
language content is dropped rather than falling through to train). Rows from
non-holdout images that never had a split go to train/val/test by a hash of
``parent_id``, so all lines of one page share a split. Sources listed in
``DROP_SOURCES`` (including duplicates like ``ru_hw_pages`` and
``th_hw_textdisjoint``) are excluded from every split.

    .venv/bin/python -m lr_model.data.lines_splits --out data/lines_v2/splits_v4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from lr_model.data.lines import DROP_SOURCES, OUT_DIR
from lr_model.data.splits import has_language_content

CAPS = {"train": 15000, "val": 600, "test": 1500, "holdout": 3000}
SPLITS = tuple(CAPS)

# Sources reserved exclusively for cross-source holdout evaluation.
# No row from these sources may ever enter train, val, or test.
HOLDOUT_SOURCES = frozenset(
    {
        "da_diem",
        "vi_lines",
        "ivrit_ai_he",
        "indic_hw_wild_hi",
        "catmus_modern_hw",
        "sv_riksarkivet_svea_lines",
        "uk_hw_pages",
    }
)


def split_of(row: dict) -> str | None:
    """Assign a split, or None to drop the row."""
    src = row["source"]
    if src in DROP_SOURCES:
        return None
    if src in HOLDOUT_SOURCES:
        return "holdout" if has_language_content(row) else None
    if row.get("split") in ("train", "val", "test"):
        return row["split"]
    h = int(hashlib.sha1(str(row["parent_id"]).encode()).hexdigest()[:8], 16) / 2**32
    return "train" if h < 0.9 else "val" if h < 0.95 else "test"


def build(root: Path, seed: int = 0, out_dir: Path | None = None) -> dict:
    out_dir = out_dir or root / "splits"
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for f in sorted((root / "rows").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            sp = split_of(r)
            if sp is None:
                continue
            r["split"] = sp
            groups[(sp, r["source"], r["language"])].append(r)
    rng = random.Random(seed)
    out: dict[str, list[dict]] = defaultdict(list)
    for (split, _, _), rows in sorted(groups.items()):
        rng.shuffle(rows)
        out[split] += rows[: CAPS[split]]

    # Hard leak guards: holdout sources and dropped sources must never leak.
    non_holdout_srcs = {r["source"] for s in ("train", "val", "test") for r in out[s]}
    holdout_srcs = {r["source"] for r in out["holdout"]}
    overlap = non_holdout_srcs & holdout_srcs
    assert not overlap, f"holdout sources leaked into train/val/test: {sorted(overlap)}"
    dropped = (non_holdout_srcs | holdout_srcs) & set(DROP_SOURCES)
    assert not dropped, f"DROP_SOURCES present in splits: {sorted(dropped)}"

    out_dir.mkdir(exist_ok=True)
    report = {}
    for split in SPLITS:
        rows = out[split]
        rng.shuffle(rows)
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        per_lang = Counter(r["language"] for r in rows)
        report[split] = {
            lang: {
                "rows": n,
                "sources": sorted({r["source"] for r in rows if r["language"] == lang}),
                "unique_texts": len(
                    {r["text"] for r in rows if r["language"] == lang and r.get("text")}
                ),
            }
            for lang, n in sorted(per_lang.items())
        }
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(OUT_DIR))
    ap.add_argument("--out", default=None, help="splits folder (default: <root>/splits)")
    args = ap.parse_args(argv)
    report = build(Path(args.root), out_dir=Path(args.out) if args.out else None)
    for split, langs in report.items():
        print(split, {lang: v["rows"] for lang, v in langs.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
