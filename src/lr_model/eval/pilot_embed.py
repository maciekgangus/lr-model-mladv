"""Dump a metric checkpoint's embeddings once, for the metric-learning pilot.

Embeds a sample of every split with a trained :class:`~lr_model.models.metric.MetricNet`
and saves, per row, the backbone feature (input of the projection head, for the
frozen-feature heads of :mod:`lr_model.eval.pilot`) and the L2-normalised
embedding, with the row's language, source, page and role:

* ``train``  - seen languages, train split, real and synthetic: prototypes, new heads
* ``test``   - seen languages, test split (sources seen in training)
* ``pilot`` / ``final`` - the holdout split, halved per page by a hash of
  ``parent_id``: methods are chosen on ``pilot``; ``final`` is kept for the end
* ``unseen`` - held-out languages (``data.exclude_languages``), every split

Writes ``<run>/pilot/{arrays.npz,rows.jsonl}``. Everything after this step runs
on these files, on CPU, in minutes.

    .venv/bin/python -m lr_model.eval.pilot_embed --run experiments/v3_line_cnn
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict

import numpy as np

from lr_model.eval.evaluate import find_run_dir
from lr_model.train.train import TrainConfig, resolve_dir

# lines per (source, language) and role
CAPS = {"train": 600, "test": 400, "holdout": 2000, "unseen": 400}


def part_of(row: dict) -> str:
    """``pilot`` or ``final``: half of the holdout pages each, stable across runs."""
    key = str(row.get("parent_id") or row["id"])
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 2**32
    return "pilot" if h < 0.5 else "final"


def sample(splits_dir, seen: set[str], unseen: set[str], excl: set[str], rng) -> list[dict]:
    """Rows of every role, at most ``CAPS[role]`` per (source, language)."""
    from lr_model.data.dataset import load_split

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for split in ("train", "test", "holdout", "val"):
        path = splits_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        for r in load_split(path):
            lang, src = r["language"], r["source"]
            if src in excl or src.startswith("augmented"):
                continue
            if lang in unseen:
                role = "unseen"
            elif lang in seen and split in ("train", "test", "holdout"):
                role = split
            else:
                continue
            groups[(role, src, lang)].append(r)
    out = []
    for (role, _, _), rows in sorted(groups.items()):
        rng.shuffle(rows)
        for r in rows[: CAPS[role]]:
            out.append({**r, "role": part_of(r) if role == "holdout" else role})
    return out


def embed(model, rows, cfg, device, torch, batch_size: int, workers: int):
    """(backbone features, normalised embeddings) for ``rows``, no augmentation."""
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from lr_model.data.build_manifest import TARGET_LANGS
    from lr_model.data.dataset import ManifestDataset

    ds = ManifestDataset(
        rows,
        root=resolve_dir(cfg.data.get("root", "data/processed")),
        image_size=cfg.data.get("image_size", 384),
        langs=TARGET_LANGS,
        page_mode=cfg.data.get("page_mode", "full"),
        line_size=cfg.data.get("line_size"),
    )
    assert len(ds.rows) == len(rows), "every row must keep its place"
    dl = DataLoader(ds, batch_size=batch_size, num_workers=workers)
    import contextlib

    feats, embs = [], []
    model.eval()
    with torch.no_grad():
        for x, _ in dl:
            x = (x.to(device).float() - model.mean) / model.std
            # on CPU no autocast at all: even a disabled CUDA autocast may query the driver
            amp = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device == "cuda"
                else contextlib.nullcontext()
            )
            with amp:
                f = model.net.backbone(x)
            f = f.float()
            feats.append(f.cpu())
            embs.append(F.normalize(model.net.proj(f), dim=1).cpu())
    return torch.cat(feats).numpy(), torch.cat(embs).numpy()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=None, help="experiments/<run_name> (default: newest)")
    ap.add_argument("--checkpoint", default="best.pt", help="best.pt or last.pt")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--device", default="auto", help="auto, cpu or cuda; cpu never touches the GPU driver"
    )
    args = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F

    from lr_model.models.build import build_model

    run_dir = find_run_dir(args.run)
    payload = torch.load(
        run_dir / "checkpoints" / args.checkpoint, map_location="cpu", weights_only=False
    )
    cfg = TrainConfig(
        **{k: v for k, v in payload["config"].items() if k in TrainConfig.__dataclass_fields__}
    )
    if cfg.model.get("name") != "metric":
        raise SystemExit(f"{run_dir} is not a metric model (model.name={cfg.model.get('name')})")
    langs = payload["langs"]
    seen = [k for k, _ in sorted(langs.items(), key=lambda kv: kv[1])]
    unseen = sorted(cfg.data.get("exclude_languages", []))
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    model = build_model({**cfg.model, "pretrained": False}).to(device)
    model.load_state_dict(payload["model"])

    rows = sample(
        resolve_dir(cfg.data["splits_dir"]),
        set(seen),
        set(unseen),
        set(cfg.data.get("exclude_sources", [])),
        np.random.default_rng(cfg.seed),
    )
    counts = defaultdict(int)
    for r in rows:
        counts[r["role"]] += 1
    print(f"embedding {len(rows)} rows: {dict(counts)} on {device}", flush=True)
    feats, emb = embed(model, rows, cfg, device, torch, args.batch_size, args.workers)

    out = run_dir / "pilot"
    out.mkdir(exist_ok=True)
    protos = F.normalize(model.net.prototypes.detach().float().cpu(), dim=1).numpy()
    np.savez_compressed(
        out / "arrays.npz",
        feats=feats.astype(np.float32),
        emb=emb.astype(np.float32),
        protos=protos.astype(np.float32),
        seen=np.array(seen),
        unseen=np.array(unseen),
    )
    keep = ("id", "parent_id", "language", "source", "role")
    with (out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: r.get(k) for k in keep}) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
