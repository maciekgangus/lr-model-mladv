"""Train/val/test/holdout splits of ``data/lines_v2`` -> ``data/lines_v2/splits``.

Every row already carries the split of the image it was cut from (holdout
sources stay test-only). Rows from images that never had a split (sources
downloaded after the original splits) go to train/val/test by a hash of the
image id, so all lines of one page share a split.

Balance and diversity:

* each (source, language) pair is capped per split (``CAPS``), so a source
  with 40k lines cannot drown a language's smaller sources, and the synthetic
  lines get their own cap per language;
* the training sampler (:class:`lr_model.train.train_metric.LangSourceBatchSampler`)
  then draws the same number of samples per language in every batch and
  rotates through that language's sources, so every language is seen equally
  often and from all of its sources.

    .venv/bin/python -m lr_model.data.lines_splits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from lr_model.data.lines import OUT_DIR

CAPS = {"train": 15000, "val": 600, "test": 1500, "holdout": 3000}
SPLITS = tuple(CAPS)


def split_of(row: dict) -> str:
    if row["split"] in SPLITS:
        return row["split"]
    h = int(hashlib.sha1(str(row["parent_id"]).encode()).hexdigest()[:8], 16) / 2**32
    return "train" if h < 0.9 else "val" if h < 0.95 else "test"


def build(root: Path, seed: int = 0, out_dir: Path | None = None) -> dict:
    out_dir = out_dir or root / "splits"
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for f in sorted((root / "rows").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            r["split"] = split_of(r)
            groups[(r["split"], r["source"], r["language"])].append(r)
    rng = random.Random(seed)
    out: dict[str, list[dict]] = defaultdict(list)
    for (split, _, _), rows in sorted(groups.items()):
        rng.shuffle(rows)
        out[split] += rows[: CAPS[split]]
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
