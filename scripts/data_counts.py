"""Lines per language: the old image manifest, the built line dataset, its capped
splits, and what the new sources would add -> ``<out>`` (JSON).

    .venv/bin/python scripts/data_counts.py --out docs/data_counts.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from lr_model.data.dataset import is_historical

# train lines the new public sources would add under the 15,000 cap (notebooks/new_data.ipynb)
NEW_SOURCES = {
    "fi": {"aida_fi": 15000},
    "no": {"norhand_no": 15000},
    "fr": {"belfort_fr": 15000, "popp_fr": 4794, "catmus_medieval_fr": 5073},
    "es": {"catmus_medieval_es": 15000},
    "ca": {"esposalles_ca": 3827, "catmus_medieval_ca": 862},
    "en": {"catmus_medieval_en": 538},
}
MODERN_NEW = {"aida_fi", "norhand_no", "belfort_fr", "popp_fr"}


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--lines", default="data/lines_v2")
    ap.add_argument("--out", default="docs/data_counts.json")
    args = ap.parse_args()
    processed, lines = Path(args.processed), Path(args.lines)
    out: dict = defaultdict(lambda: defaultdict(int))

    # before: the image manifest and its splits (pages, lines, words, characters)
    for split in ("train", "val", "test", "holdout"):
        for r in read(processed / "splits" / f"{split}.jsonl"):
            out[r["language"]][f"old_{split}"] += 1
    for r in read(processed / "manifest.jsonl"):
        out[r["language"]]["old_manifest"] += 1

    # now: every built line, then the capped splits
    for f in (lines / "rows").glob("*.jsonl"):
        for r in read(f):
            kind = "synth" if r["source"] == "synth" else "real"
            out[r["language"]][f"built_{kind}"] += 1
    for split in ("train", "val", "test", "holdout"):
        sources: dict[str, Counter] = defaultdict(Counter)
        for r in read(lines / "splits" / f"{split}.jsonl"):
            lang, src = r["language"], r["source"]
            if src == "synth":
                out[lang][f"{split}_synth"] += 1
            else:
                out[lang][f"{split}_real"] += 1
                out[lang][f"{split}_real_{'historical' if is_historical(src) else 'modern'}"] += 1
            sources[lang][src] += 1
        if split == "train":
            for lang, c in sources.items():
                out[lang]["train_sources"] = len([s for s in c if s != "synth"])

    # will be: the new sources on top of the current train split
    for lang, new in NEW_SOURCES.items():
        out[lang]["new_train_real"] = sum(new.values())
        out[lang]["new_train_modern"] = sum(n for s, n in new.items() if s in MODERN_NEW)

    Path(args.out).write_text(json.dumps({k: dict(v) for k, v in sorted(out.items())}, indent=1))
    print(f"{len(out)} languages -> {args.out}")


if __name__ == "__main__":
    main()
