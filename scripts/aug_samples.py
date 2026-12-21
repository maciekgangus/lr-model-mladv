"""Real training lines as the model sees them: the line, then live augmented samples.

Goes through the training dataset itself (``build_datasets``), so every online
augmentation of the config is in the samples. Rows are picked by a seeded draw
over the sorted train rows, so two checkouts with the same splits show the same
lines: run it once from the old code and once from the new one to compare.

    .venv/bin/python scripts/aug_samples.py --config configs/v3_line_cnn.yaml \
        --set train.mix_p=0.5 --out docs/img/augment/after
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from lr_model.data.preprocess import line_canvas, load_row_image
from lr_model.train.train import TrainConfig, build_datasets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/v3_line_cnn.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    ap.add_argument("--lines", type=int, default=2, help="real lines per language")
    ap.add_argument("--samples", type=int, default=4, help="augmented samples per line")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="one PNG per language goes here")
    args = ap.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        getattr(cfg, section)[name] = yaml.safe_load(value)
    ds = build_datasets(cfg, splits=("train",))["train"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(ds.rows)), key=lambda i: ds.rows[i]["image"])
    rng = np.random.default_rng(args.seed)
    h, w = ds.line_size
    gap = np.full((6, w, 3), 255, np.uint8)
    for lang in sorted(ds.langs):
        real = [
            i for i in order if ds.rows[i]["language"] == lang and ds.rows[i]["source"] != "synth"
        ]
        pool = real or [i for i in order if ds.rows[i]["language"] == lang]
        if not pool:  # in the label map but without training lines
            continue
        strips = []
        for i in rng.choice(pool, min(args.lines, len(pool)), replace=False):
            strips.append(line_canvas(load_row_image(ds.rows[i], ds.root), h, w))
            strips += [ds[int(i)][0].numpy().transpose(1, 2, 0) for _ in range(args.samples)]
            strips.append(np.full((14, w, 3), 255, np.uint8))
        sheet = np.concatenate([s for strip in strips for s in (strip, gap)])
        cv2.imwrite(str(out / f"{lang}.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"{len(list(out.glob('*.png')))} languages -> {out}")


if __name__ == "__main__":
    main()
