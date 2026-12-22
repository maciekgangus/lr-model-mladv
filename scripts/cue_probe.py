"""How much of the language and the source a sample gives away without its text.

For a fixed draw of real train lines (per language, seeded, the same in every
checkout), each line goes through the training dataset ``--draws`` times and
every sample is reduced to 18 global image statistics: paper and ink colour and
brightness, contrast, noise, saturation, ink share and vertical extent. A
classifier that sees only these numbers cannot read; whatever it gets right it
gets from paper, ink, scanner and size. Writes ``<out>`` (npz: features,
language, source) for ``notebooks`` to compare checkouts and configs.

    .venv/bin/python scripts/cue_probe.py --config configs/v4_line_cnn.yaml --out /tmp/cues_v4.npz
"""

from __future__ import annotations

import argparse

import numpy as np
import yaml

from lr_model.train.train import TrainConfig, build_datasets


def features(img: np.ndarray) -> np.ndarray:
    """18 statistics of an RGB uint8 line image; none of them depends on the letters."""
    x = img.astype(np.float32)
    grey = x.mean(2)
    ink = grey < np.percentile(grey, 15)
    paper, strokes = x[~ink], x[ink]
    rows = np.where(ink.mean(1) > 0.02)[0]
    sat = x.max(2) - x.min(2)
    return np.concatenate(
        [
            paper.mean(0),
            paper.std(0),
            strokes.mean(0) if len(strokes) else np.zeros(3),
            [grey.mean(), grey.std(), paper.mean() - (strokes.mean() if len(strokes) else 0)],
            [np.abs(np.diff(grey, axis=1)).mean(), sat.mean()],
            [ink.mean(), (rows[-1] - rows[0] + 1) / len(grey) if len(rows) else 0.0],
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/v3_line_cnn.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    ap.add_argument("--per-lang", type=int, default=200)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", action="store_true", help="no augmentation at all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        getattr(cfg, section)[name] = yaml.safe_load(value)
    ds = build_datasets(cfg, splits=("train",))["train"]
    ds.train = not args.raw
    order = sorted(range(len(ds.rows)), key=lambda i: ds.rows[i]["image"])
    rng = np.random.default_rng(args.seed)
    feats, langs, sources, lines = [], [], [], []
    for lang in sorted(ds.langs):
        real = [
            i for i in order if ds.rows[i]["language"] == lang and ds.rows[i]["source"] != "synth"
        ]
        for i in rng.choice(real, min(args.per_lang, len(real)), replace=False) if real else []:
            for _ in range(args.draws):
                feats.append(features(ds[int(i)][0].numpy().transpose(1, 2, 0)))
                langs.append(lang)
                sources.append(ds.rows[int(i)]["source"])
                lines.append(int(i))
    np.savez(
        args.out,
        features=np.array(feats),
        language=np.array(langs),
        source=np.array(sources),
        line=np.array(lines),
    )
    print(f"{len(feats)} samples, {len(set(langs))} languages -> {args.out}")


if __name__ == "__main__":
    main()
