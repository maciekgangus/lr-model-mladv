"""Embed real lines of every language with a trained metric model, for latent-space figures.

Writes ``<run>/latent.json``: a 2-D t-SNE point per line (``points``), the cosine
similarity of the language centroids (``cos``, rows and columns in ``langs``
order) and the held-out languages. Seen languages come from test + holdout, the
held-out ones from every split (they were never trained on); synthetic lines
are left out.

    .venv/bin/python scripts/latent_embed.py --run experiments/v3_line_cnn
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.manifold import TSNE

from lr_model.eval.unseen import embed, sample_rows
from lr_model.models.build import build_model
from lr_model.train.train import TrainConfig, resolve_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="experiments/<run_name>")
    ap.add_argument("--per-lang", type=int, default=30, help="lines per language")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = torch.load(run / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    cfg = TrainConfig(
        **{k: v for k, v in payload["config"].items() if k in TrainConfig.__dataclass_fields__}
    )
    model = build_model({**cfg.model, "pretrained": False}).to(device)
    model.load_state_dict(payload["model"])
    held = set(cfg.data.get("exclude_languages", []))

    rng = np.random.default_rng(args.seed)
    splits = resolve_dir(cfg.data["splits_dir"])
    rows = sample_rows(
        splits, ("train", "val", "test", "holdout"), lambda lang: lang in held, 200, rng
    )
    rows += sample_rows(splits, ("test", "holdout"), lambda lang: lang not in held, 200, rng)
    by_lang: dict[str, list[dict]] = {}
    for r in rows:
        by_lang.setdefault(r["language"], []).append(r)
    pick = []
    for lang in sorted(by_lang):
        rs = by_lang[lang]
        pick += [rs[i] for i in rng.permutation(len(rs))[: args.per_lang]]

    emb = embed(model, pick, cfg, device, torch, 128, 8)
    xy = TSNE(init="pca", random_state=args.seed, perplexity=30).fit_transform(emb)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    langs = sorted(by_lang)
    cent = np.stack(
        [emb[[i for i, r in enumerate(pick) if r["language"] == lang]].mean(0) for lang in langs]
    )
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    out = {
        "held": sorted(held),
        "langs": langs,
        "points": [
            {"l": r["language"], "x": round(float(a), 3), "y": round(float(b), 3)}
            for r, (a, b) in zip(pick, xy)
        ],
        "cos": [[round(float(v), 2) for v in row] for row in cent @ cent.T],
    }
    (run / "latent.json").write_text(json.dumps(out))
    print(f"{len(pick)} lines, {len(langs)} languages -> {run / 'latent.json'}")


if __name__ == "__main__":
    main()
