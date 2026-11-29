"""Evaluation over the test split: macro-F1, per-language F1, top-3,
confusion matrix (png) + markdown report into the run dir.

torch/matplotlib imported lazily — config/CLI plumbing works without them.

Run on the GPU box:
    uv run python -m lr_model.eval.evaluate --run experiments/baseline
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from lr_model.train.train import EXPERIMENTS, REPO_ROOT


def compute_metrics(
    y_true: list[int], y_pred: list[int], langs: dict[str, int], top3_ok: int, total: int
) -> dict:
    inv = {v: k for k, v in langs.items()}
    per_lang: dict[str, dict] = {}
    tp: dict[int, int] = defaultdict(int)
    fp: dict[int, int] = defaultdict(int)
    fn: dict[int, int] = defaultdict(int)
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    f1s = []
    for idx in sorted(set(y_true) | set(y_pred)):
        denom = 2 * tp[idx] + fp[idx] + fn[idx]
        f1 = 2 * tp[idx] / denom if denom else 0.0
        f1s.append(f1)
        per_lang[inv.get(idx, str(idx))] = {
            "f1": round(f1, 4),
            "support": int(fn[idx] + tp[idx]),
            "recall": round(tp[idx] / max(tp[idx] + fn[idx], 1), 4),
        }
    return {
        "macro_f1": round(sum(f1s) / max(len(f1s), 1), 4),
        "top3_acc": round(top3_ok / max(total, 1), 4),
        "n": total,
        "per_language": dict(sorted(per_lang.items())),
    }


def render_report(metrics: dict, out_md: Path) -> None:
    lines = [
        "# Eval report",
        "",
        f"- n = {metrics['n']}",
        f"- macro-F1 = **{metrics['macro_f1']}**",
        f"- top-3 acc = **{metrics['top3_acc']}**",
        "",
        "| language | F1 | recall | support |",
        "|---|---|---|---|",
    ]
    for lang, m in metrics["per_language"].items():
        lines.append(f"| {lang} | {m['f1']} | {m['recall']} | {m['support']} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=None, help="experiments/<run_name> (default: newest)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    if args.run:
        run_dir = Path(args.run)
    else:
        runs = sorted(EXPERIMENTS.glob("*"), key=lambda p: p.stat().st_mtime)
        run_dir = runs[-1]
    ckpt = run_dir / "checkpoints" / "best.pt"
    if not ckpt.exists():
        ckpt = run_dir / "best.pdparams"
    print(f"run dir: {run_dir}, checkpoint: {ckpt}")

    try:
        import torch
    except ImportError as e:
        raise SystemExit(
            "torch is required for evaluation — run on the GPU box ('ml' extra)"
        ) from e

    from torch.utils.data import DataLoader

    from lr_model.data.dataset import ManifestDataset, load_split
    from lr_model.models.build import build_model, is_paddle_model

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    langs = payload["langs"]
    if is_paddle_model(cfg["model"]["name"]):
        raise SystemExit("checkpoint is paddle-native — evaluate it with train_paddle's loop")

    splits_dir = Path(cfg["data"].get("splits_dir", "data/processed/splits"))
    if not splits_dir.is_absolute():
        splits_dir = REPO_ROOT / splits_dir
    rows = load_split(splits_dir / f"{args.split}.jsonl")
    ds = ManifestDataset(rows, image_size=cfg["data"].get("image_size", 384))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(payload["model"])
    model.eval()

    y_true, y_pred = [], []
    top3_ok = 0
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            logits = model(x)
            y_pred.extend(logits.argmax(1).cpu().tolist())
            top3_ok += (logits.topk(3, dim=1).indices.cpu() == y.unsqueeze(1)).any(1).sum().item()
            y_true.extend(y.tolist())

    metrics = compute_metrics(y_true, y_pred, langs, top3_ok, len(y_true))
    (run_dir / "eval.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    render_report(metrics, run_dir / "eval.md")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        inv = {v: k for k, v in langs.items()}
        n = len(langs)
        cm = np.zeros((n, n), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n), [inv.get(i, str(i)) for i in range(n)], rotation=90)
        ax.set_yticks(range(n), [inv.get(i, str(i)) for i in range(n)])
        ax.set_title(f"confusion matrix ({args.split}) — macro-F1 {metrics['macro_f1']}")
        fig.tight_layout()
        fig.savefig(run_dir / "confusion.png", dpi=110)
    except ImportError:
        pass
    print(json.dumps({k: metrics[k] for k in ("macro_f1", "top3_acc", "n")}, indent=2))
    print(f"report: {run_dir / 'eval.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
