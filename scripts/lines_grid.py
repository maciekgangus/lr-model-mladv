"""Contact sheet of ``data/lines_v2``: a few random lines per source, one row per source.

.venv/bin/python scripts/lines_grid.py --per-source 4 --out /tmp/lines.jpg
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/lines_v2")
ap.add_argument("--per-source", type=int, default=4)
ap.add_argument("--cell-width", type=int, default=420)
ap.add_argument("--out", default="/tmp/lines.jpg")
args = ap.parse_args()

root, h, w, label_w = Path(args.root), 48, args.cell_width, 170
random.seed(0)
strips = []
for f in sorted((root / "rows").glob("*.jsonl")):
    rows = [json.loads(line) for line in f.open(encoding="utf-8")]
    picks = random.sample(rows, min(args.per_source, len(rows)))
    strip = np.full((h + 4, label_w + args.per_source * (w + 4), 3), 255, np.uint8)
    cv2.putText(
        strip, f"{f.stem[:18]} {len(rows)}", (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1
    )
    for i, r in enumerate(picks):
        im = cv2.imread(str(root / r["image"]))
        im = cv2.resize(im, (max(1, round(im.shape[1] * h / im.shape[0])), h))[:, :w]
        x = label_w + i * (w + 4)
        strip[2 : 2 + h, x : x + im.shape[1]] = im
    strips.append(strip)
cv2.imwrite(args.out, np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"{len(strips)} sources -> {args.out}")
