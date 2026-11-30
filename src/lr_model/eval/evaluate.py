"""Evaluation over the test split: macro-F1, per-language F1, top-3,
confusion matrix (png) + markdown report into the run dir.

torch/matplotlib imported lazily — config/CLI plumbing works without them.

Run on the GPU box:
    uv run python -m lr_model.eval.evaluate --run experiments/baseline_cnn
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from lr_model.train.train import EXPERIMENTS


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
        f"- accuracy = **{metrics.get('acc', '-')}**",
        f"- macro-F1 = **{metrics['macro_f1']}**",
        f"- top-3 acc = **{metrics['top3_acc']}**",
        "",
        "| language | F1 | recall | support |",
        "|---|---|---|---|",
    ]
    for lang, m in metrics["per_language"].items():
        lines.append(f"| {lang} | {m['f1']} | {m['recall']} | {m['support']} |")
    if metrics.get("per_source_acc"):
        lines += ["", "| source | acc | n |", "|---|---|---|"]
        for src, m in metrics["per_source_acc"].items():
            lines.append(f"| {src} | {m['acc']} | {m['n']} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def find_run_dir(run: str | None) -> Path:
    """``run`` or the newest experiments/<run> that has a torch checkpoint."""
    if run:
        return Path(run)
    runs = [p for p in EXPERIMENTS.glob("*") if (p / "checkpoints" / "best.pt").exists()]
    if not runs:
        raise SystemExit(f"no experiments/<run>/checkpoints/best.pt under {EXPERIMENTS}")
    return max(runs, key=lambda p: (p / "checkpoints" / "best.pt").stat().st_mtime)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=None, help="experiments/<run_name> (default: newest)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)

    run_dir = find_run_dir(args.run)
    ckpt = run_dir / "checkpoints" / "best.pt"
    print(f"run dir: {run_dir}, checkpoint: {ckpt}")

    try:
        import torch
    except ImportError as e:
        raise SystemExit(
            "torch is required for evaluation — run on the GPU box ('ml' extra)"
        ) from e

    from lr_model.models.build import build_model
    from lr_model.train.train import TrainConfig, build_datasets, make_loader, predict

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = TrainConfig(
        **{k: v for k, v in payload["config"].items() if k in TrainConfig.__dataclass_fields__}
    )
    langs = payload["langs"]
    lang_list = [k for k, _ in sorted(langs.items(), key=lambda kv: kv[1])]
    cfg.train["batch_size"] = args.batch_size
    cfg.train["num_workers"] = args.workers
    cfg.train["max_test_samples"] = None
    ds = build_datasets(cfg, splits=(args.split,), langs=lang_list)[args.split]
    ds.train = False
    dl = make_loader(ds, cfg, torch, train=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model({**cfg.model, "pretrained": False}).to(device)
    model.load_state_dict(payload["model"])
    y_true, y_pred, top3_ok = predict(model, dl, device, torch)

    metrics = compute_metrics(y_true, y_pred, langs, top3_ok, len(y_true))
    metrics["acc"] = round(sum(t == p for t, p in zip(y_true, y_pred)) / max(len(y_true), 1), 4)
    # per-source accuracy: in-the-wild benchmarks vs held-out parts of train sources
    per_src: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row, t, p in zip(ds.rows, y_true, y_pred):
        per_src[row["source"]][0] += int(t == p)
        per_src[row["source"]][1] += 1
    metrics["per_source_acc"] = {
        s: {"acc": round(c / n, 4), "n": n} for s, (c, n) in sorted(per_src.items())
    }
    (run_dir / f"eval_{args.split}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    render_report(metrics, run_dir / f"eval_{args.split}.md")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        n = len(lang_list)
        cm = np.zeros((n, n), dtype=float)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)  # row-normalised (recall)
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n), lang_list, rotation=90)
        ax.set_yticks(range(n), lang_list)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(
            f"confusion matrix ({args.split}, row-normalised) — macro-F1 {metrics['macro_f1']}"
        )
        fig.tight_layout()
        fig.savefig(run_dir / f"confusion_{args.split}.png", dpi=110)
    except ImportError:
        pass
    print(json.dumps({k: metrics[k] for k in ("acc", "macro_f1", "top3_acc", "n")}, indent=2))
    print(f"report: {run_dir / f'eval_{args.split}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
