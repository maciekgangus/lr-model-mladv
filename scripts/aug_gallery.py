"""Every train augmentation applied on its own to the same line, then the whole pipeline.

The second image is the partner line of the same language and source that splice and
bleed-through take their content from. With ``--lang`` both are drawn from the
real train lines of that language instead.

    .venv/bin/python scripts/aug_gallery.py line.jpg partner.jpg --out docs/img/plots/12_augmentations.png
    .venv/bin/python scripts/aug_gallery.py --lang ar --out docs/img/augment/ops_ar.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from lr_model.augment import distort, mix
from lr_model.augment.bgswap import BackgroundPool, photo_effects, swap_background
from lr_model.data.dataset import augment_uint8, not_a_line
from lr_model.data.preprocess import line_canvas

H, W = 48, 768  # data.line_size of the line configs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("line", nargs="?")
    ap.add_argument("partner", nargs="?")
    ap.add_argument("--lang", default=None, help="draw both lines from this language's train rows")
    ap.add_argument("--root", default="data/lines_v2")
    ap.add_argument("--bg-dir", default=None, help="background pool for the swap (optional)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="docs/img/plots/12_augmentations.png")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.lang:
        root = Path(args.root)
        rows = [json.loads(x) for x in open(root / "splits" / "train.jsonl", encoding="utf-8")]
        rows = sorted(
            (
                r
                for r in rows
                if r["language"] == args.lang and r["source"] != "synth" and not not_a_line(r)
            ),
            key=lambda r: r["image"],
        )
        first = rows[rng.integers(len(rows))]
        mates = [r for r in rows if r["source"] == first["source"] and r is not first]
        second = mates[rng.integers(len(mates))] if mates else first
        line, partner = (
            cv2.imread(str(root / first["image"])),
            cv2.imread(str(root / second["image"])),
        )
    else:
        line, partner = cv2.imread(args.line), cv2.imread(args.partner)
    pool = BackgroundPool(args.bg_dir)
    rgb = lambda bgr: line_canvas(bgr, H, W)  # noqa: E731
    on_canvas = lambda f: f(line_canvas(line, H, W, rng))  # noqa: E731

    def pipeline() -> np.ndarray:
        raw = mix.mix_line(line, partner, rng)
        img = line_canvas(distort.distort_line(raw, rng), H, W, rng)
        if rng.random() < 0.5:
            img = swap_background(img, pool, rng)
        return augment_uint8(img, rng)

    panels = [
        ("original", rgb(line)),
        ("stroke width", rgb(distort.stroke_width(line, rng))),
        ("slant and stretch", rgb(distort.shear_scale(line, rng))),
        ("elastic wobble", rgb(distort.elastic(line, rng))),
        ("wavy baseline (new)", rgb(distort.wavy(line, rng))),
        ("skew, up to 8 degrees, less on long lines (new)", rgb(distort.skew(line, rng))),
        ("low resolution (new)", rgb(distort.low_res(line, rng))),
        ("upside down (new)", rgb(distort.upside_down(line))),
        ("words reordered and dropped (new)", rgb(mix.shuffle_words(line, rng))),
        ("spliced with another line (new)", rgb(mix.splice(line, partner, rng))),
        ("bleed-through (new)", rgb(mix.bleed_through(line, partner, rng))),
        ("broken ink (new)", rgb(mix.ink_breaks(line, rng))),
        ("cutout (new)", rgb(mix.cutout(line, rng))),
        *[
            (
                f"background swap, procedural paper {i + 1} (new)",
                on_canvas(lambda im: swap_background(im, BackgroundPool(None), rng)),
            )
            for i in range(3)
        ],
        *[
            (
                f"background swap, {era} paper (new: era swap)",
                on_canvas(lambda im, e=era: swap_background(im, BackgroundPool(None), rng, era=e)),
            )
            for era in ("aged", "modern")
        ],
        (
            "background swap, pool of real backgrounds",
            on_canvas(lambda im: swap_background(im, pool, rng)),
        ),
        ("lighting, shadow, noise, JPEG", on_canvas(lambda im: photo_effects(im, rng))),
        ("rotation, contrast, polarity", on_canvas(lambda im: augment_uint8(im, rng))),
        *[(f"full pipeline, sample {i + 1}", pipeline()) for i in range(4)],
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 0.95 * len(panels)))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=9, loc="left", pad=2)
        ax.axis("off")
    fig.tight_layout(h_pad=0.4)
    fig.savefig(args.out, dpi=110)
    print(args.out)


if __name__ == "__main__":
    main()
