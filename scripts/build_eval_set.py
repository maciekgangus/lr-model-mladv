"""Render the frozen evaluation set: real lines only, each in three versions.

Parts (one ``part`` per row in ``index.jsonl``):

* ``known_source``: the test split, new pages and writers of training sources;
* ``unseen_archive``: the holdout split, sources training never saw;
* ``unseen_lang``: every split of the languages left out of training.

Each line is written as ``clean/``, ``train_aug/`` (the v5 training
augmentation, seeded) and ``unseen/`` (two ops of ``lr_model.eval.unseen_aug``)
PNGs at the model's line size, so every variant is scored on identical pixels.

    python scripts/build_eval_set.py --config configs/v5_line_cnn.yaml --out data/eval_v1
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from lr_model.data.build_manifest import TARGET_LANGS
from lr_model.data.dataset import ManifestDataset, is_historical, load_split
from lr_model.eval.unseen_aug import unseen_augment
from lr_model.train.train import resolve_dir


def pick_rows(splits_dir: Path, held_out: set[str], cap: int) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for split in ("train", "val", "test", "holdout"):
        for r in load_split(splits_dir / f"{split}.jsonl"):
            if r["source"] == "synth" or r["source"].startswith("augmented"):
                continue
            if r["language"] in held_out:
                part = "unseen_lang"
            elif split == "test":
                part = "known_source"
            elif split == "holdout":
                part = "unseen_archive"
            else:
                continue
            groups[(part, r["source"], r["language"])].append({**r, "part": part})
    rows = []
    for key in sorted(groups):
        g = groups[key]
        random.Random(f"{key}").shuffle(g)
        rows += g[:cap]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/v5_line_cnn.yaml")
    ap.add_argument("--out", default="data/eval_v1")
    ap.add_argument("--cap", type=int, default=200, help="lines per (part, source, language)")
    ap.add_argument("--seed", type=int, default=20261225)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    d, t = cfg["data"], cfg["train"]
    rows = pick_rows(resolve_dir(d["splits_dir"]), set(d.get("exclude_languages", [])), a.cap)
    common = dict(root=resolve_dir(d["root"]), langs=list(TARGET_LANGS), line_size=d["line_size"])
    clean = ManifestDataset(rows, train=False, **common)
    aug = ManifestDataset(
        clean.rows,
        train=True,
        bg_swap_p=t["bg_swap_p"],
        distort_p=t["distort_p"],
        mix_p=t["mix_p"],
        era_swap_p=t["era_swap_p"],
        bg_dir=resolve_dir(d.get("bg_dir", "data/processed/backgrounds")),
        **common,
    )
    aug.seed = a.seed
    out = resolve_dir(a.out)
    for v in ("clean", "train_aug", "unseen"):
        (out / v).mkdir(parents=True, exist_ok=True)
    with (out / "index.jsonl").open("w", encoding="utf-8") as fh:
        for i, row in enumerate(clean.rows):
            img = clean[i][0].numpy().transpose(1, 2, 0)
            bad, ops = unseen_augment(img.copy(), np.random.default_rng((a.seed, i)))
            name = f"{i:06d}.png"
            for v, im in (
                ("clean", img),
                ("train_aug", aug[i][0].numpy().transpose(1, 2, 0)),
                ("unseen", bad),
            ):
                cv2.imwrite(
                    str(out / v / name), cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2BGR)
                )
            fh.write(
                json.dumps(
                    {
                        "file": name,
                        "id": row["id"],
                        "language": row["language"],
                        "source": row["source"],
                        "part": row["part"],
                        "era": "historical" if is_historical(row["source"]) else "modern",
                        "unseen_ops": ops,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if i % 1000 == 0:
                print(i, "/", len(clean.rows), flush=True)
    print("done", len(clean.rows), "lines ->", out)


if __name__ == "__main__":
    main()
