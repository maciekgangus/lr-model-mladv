"""Per-language table of the real line data in a splits directory, with samples.

Counts real lines (no synthetic rows) per language over all splits, split into
modern and historical sources (``dataset.HISTORICAL_SOURCES``), lists the
sources, and draws one sample line per source.

    python scripts/data_table.py --splits data/lines_v2/splits_v3 --out docs/data_v6
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from lr_model.data.dataset import is_historical, load_split
from lr_model.data.preprocess import line_canvas, load_row_image
from lr_model.train.train import resolve_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", default="data/lines_v2/splits_v3")
    ap.add_argument("--root", default="data/lines_v2")
    ap.add_argument("--out", default="docs/data_v6")
    a = ap.parse_args()
    by = defaultdict(lambda: defaultdict(list))
    split_n = defaultdict(lambda: defaultdict(int))
    for split in ("train", "val", "test", "holdout"):
        for r in load_split(resolve_dir(a.splits) / f"{split}.jsonl"):
            if r["source"] == "synth" or r["source"].startswith("augmented"):
                continue
            by[r["language"]][r["source"]].append(r)
            split_n[r["language"]][split] += 1
    out = resolve_dir(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "| language | lines | modern | historical | train | test | holdout | sources |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rng = random.Random(0)
    sheet = []
    for lang in sorted(by):
        srcs = by[lang]
        modern = sum(len(v) for s, v in srcs.items() if not is_historical(s))
        hist = sum(len(v) for s, v in srcs.items() if is_historical(s))
        names = ", ".join(
            f"{s} ({len(v)}{', hist.' if is_historical(s) else ''})"
            for s, v in sorted(srcs.items(), key=lambda kv: -len(kv[1]))
        )
        n = split_n[lang]
        lines.append(
            f"| {lang} | {modern + hist} | {modern} | {hist} | {n['train']} | {n['test']} | {n['holdout']} | {names} |"
        )
        for s, v in sorted(srcs.items()):
            img = load_row_image(rng.choice(v), resolve_dir(a.root))
            if img is None:
                continue
            row = line_canvas(img, 40, 640, None)
            label = np.full((40, 200, 3), 255, np.uint8)
            cv2.putText(
                label, f"{lang} {s}"[:24], (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1
            )
            sheet.append(np.concatenate([label, cv2.cvtColor(row, cv2.COLOR_RGB2BGR)], 1))
    (out / "data_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for i in range(0, len(sheet), 40):
        cv2.imwrite(
            str(out / f"samples_{i // 40}.jpg"),
            np.concatenate(sheet[i : i + 40]),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
