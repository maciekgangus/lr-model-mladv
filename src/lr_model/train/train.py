"""Training loop (torch). All torch imports are lazy — this module imports
and its config parsing works without the ``ml`` extra (tests rely on that).

Run on the GPU box:
    uv run python -m lr_model.train.train --config configs/example.yaml
    uv run python -m lr_model.train.train --config configs/example.yaml --smoke   # tiny run

Writes to ``experiments/<run_name>/``: config.json, metrics.jsonl (per epoch),
checkpoints/best.pt + last.pt, label_map.json.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = REPO_ROOT / "experiments"


@dataclass
class TrainConfig:
    seed: int = 42
    run_name: str = "baseline"
    data: dict = field(
        default_factory=lambda: {
            "splits_dir": "data/processed/splits",
            "image_size": 384,
            "max_per_lang_train": None,
        }
    )
    model: dict = field(default_factory=lambda: {"name": "baseline_cnn", "num_classes": 30})
    train: dict = field(
        default_factory=lambda: {
            "epochs": 30,
            "batch_size": 64,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "loss": "focal",  # ce | focal
            "focal_gamma": 2.0,
            "num_workers": 4,
            "max_train_samples": None,  # smoke / debugging
            "amp": True,
        }
    )
    wandb: bool = False  # enable only with WANDB_API_KEY set

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> TrainConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        # accept the old flat configs/example.yaml shape too
        merged = {**data, **{k: v for k, v in overrides.items() if v is not None}}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in merged.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)


def focal_loss(logits, targets, gamma: float = 2.0):
    """Multi-class focal loss. Defined here so this module stays importable
    without torch; the tensor ops need torch at call time."""
    import torch
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


def _build_loaders(cfg: TrainConfig, torch):
    from torch.utils.data import DataLoader

    from lr_model.data.dataset import ManifestDataset, load_split

    splits_dir = Path(cfg.data["splits_dir"])
    if not splits_dir.is_absolute():
        splits_dir = REPO_ROOT / splits_dir
    size = cfg.data.get("image_size", 384)
    train_rows = load_split(splits_dir / "train.jsonl")
    val_rows = load_split(splits_dir / "val.jsonl")
    if cfg.train.get("max_train_samples"):
        train_rows = train_rows[: cfg.train["max_train_samples"]]
    train_ds = ManifestDataset(train_rows, image_size=size)
    val_ds = ManifestDataset(val_rows, image_size=size)
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.train["batch_size"],
        shuffle=True,
        num_workers=cfg.train.get("num_workers", 4),
        generator=g,
        drop_last=True,
    )
    val_dl = DataLoader(val_ds, batch_size=cfg.train["batch_size"], shuffle=False)
    return train_dl, val_dl, train_ds.langs


def _evaluate(model, dl, device, torch):
    model.eval()
    correct = top3 = total = 0
    per_lang_correct: dict[int, int] = {}
    per_lang_total: dict[int, int] = {}
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            top3 += (logits.topk(3, dim=1).indices == y.unsqueeze(1)).any(1).sum().item()
            total += y.numel()
            for yi, pi in zip(y.tolist(), pred.tolist()):
                per_lang_total[yi] = per_lang_total.get(yi, 0) + 1
                if yi == pi:
                    per_lang_correct[yi] = per_lang_correct.get(yi, 0) + 1
    model.train()
    return {
        "acc": correct / max(total, 1),
        "top3": top3 / max(total, 1),
        "per_lang_acc": {
            k: per_lang_correct.get(k, 0) / max(v, 1) for k, v in per_lang_total.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/example.yaml")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run: 1 epoch, 256 train samples")
    args = ap.parse_args(argv)

    cfg = TrainConfig.from_yaml(args.config, run_name=args.run_name)
    if args.smoke:
        cfg.train["epochs"] = 1
        cfg.train["max_train_samples"] = 256
        cfg.train["batch_size"] = 32
        cfg.train["num_workers"] = 0
        cfg.run_name = (cfg.run_name or "baseline") + "-smoke"

    try:
        import torch
    except ImportError as e:
        raise SystemExit(
            "torch is not installed here — run on the GPU box: 'uv sync --extra dev --extra ml'"
        ) from e

    from lr_model.models.build import build_model

    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = EXPERIMENTS / cfg.run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    train_dl, val_dl, langs = _build_loaders(cfg, torch)
    (run_dir / "label_map.json").write_text(json.dumps(langs, indent=2), encoding="utf-8")

    model = build_model(cfg.model).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train["lr"], weight_decay=cfg.train.get("weight_decay", 1e-4)
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.get("amp", True) and device == "cuda")

    wandb_run = None
    if cfg.wandb:
        import os

        if os.environ.get("WANDB_API_KEY"):
            import wandb

            wandb_run = wandb.init(project="lr-model", name=cfg.run_name, config=cfg.to_dict())

    best_acc = -1.0
    metrics_path = run_dir / "metrics.jsonl"
    t0 = time.time()
    with metrics_path.open("w", encoding="utf-8") as mf:
        for epoch in range(cfg.train["epochs"]):
            model.train()
            running = 0.0
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    logits = model(x)
                    if cfg.train.get("loss", "focal") == "focal":
                        loss = focal_loss(logits, y, gamma=cfg.train.get("focal_gamma", 2.0))
                    else:
                        import torch.nn.functional as F

                        loss = F.cross_entropy(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                running += loss.item()
            sched.step()
            val = _evaluate(model, val_dl, device, torch)
            rec = {
                "epoch": epoch,
                "train_loss": running / max(len(train_dl), 1),
                "val_acc": val["acc"],
                "val_top3": val["top3"],
                "lr": sched.get_last_lr()[0],
                "secs": round(time.time() - t0, 1),
            }
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            print(json.dumps(rec), flush=True)
            if wandb_run:
                wandb_run.log(rec)
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg.to_dict(),
                    "langs": langs,
                    "epoch": epoch,
                },
                run_dir / "checkpoints" / "last.pt",
            )
            if val["acc"] > best_acc:
                best_acc = val["acc"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": cfg.to_dict(),
                        "langs": langs,
                        "epoch": epoch,
                    },
                    run_dir / "checkpoints" / "best.pt",
                )
    if wandb_run:
        wandb_run.finish()
    print(f"done: best val acc={best_acc:.4f} -> {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
