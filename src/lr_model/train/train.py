"""Training loop (torch). All torch imports are lazy — this module imports
and its config parsing works without the ``ml`` extra (tests rely on that).

Run (local GPU or rented box):
    uv run python -m lr_model.train.train --config configs/example.yaml
    uv run python -m lr_model.train.train --config configs/example.yaml --smoke   # tiny run

Writes to ``experiments/<run_name>/``: config.json, metrics.jsonl (per epoch),
checkpoints/best.pt (best val macro-F1) + last.pt, label_map.json.
"""

from __future__ import annotations

import argparse
import json
import math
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
            "use_cache": True,  # data/processed/cache/s<size> from lr_model.data.cache
        }
    )
    model: dict = field(default_factory=lambda: {"name": "baseline_cnn", "num_classes": 30})
    train: dict = field(
        default_factory=lambda: {
            "epochs": 30,
            "batch_size": 64,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "warmup_epochs": 1,
            "loss": "focal",  # ce | focal
            "focal_gamma": 2.0,
            "label_smoothing": 0.0,  # ce only
            "sampler": "sqrt_inv",  # none | sqrt_inv (class-balanced sampling)
            "augment": True,
            "num_workers": 12,
            "max_train_samples": None,  # smoke / debugging
            "max_val_samples": None,
            "amp": True,  # bf16 autocast on CUDA
            "channels_last": True,
            "compile": False,  # torch.compile (slower start, faster steps)
        }
    )
    wandb: bool = False  # enable only with WANDB_API_KEY set

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> TrainConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        merged = {**data, **{k: v for k, v in overrides.items() if v is not None}}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        cfg = cls()
        for k, v in merged.items():
            if k not in known:
                continue
            cur = getattr(cfg, k)
            # nested sections merge over defaults so partial YAMLs keep new keys
            setattr(cfg, k, {**cur, **v} if isinstance(cur, dict) and isinstance(v, dict) else v)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


def focal_loss(logits, targets, gamma: float = 2.0):
    """Multi-class focal loss. Defined here so this module stays importable
    without torch; the tensor ops need torch at call time."""
    import torch
    import torch.nn.functional as F

    ce = F.cross_entropy(logits.float(), targets, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


def class_balanced_weights(labels: list[int], power: float = 0.5) -> list[float]:
    """Per-sample weights ~ count(label)^-power (0.5 = sqrt-inverse frequency)."""
    from collections import Counter

    counts = Counter(labels)
    return [counts[y] ** -power for y in labels]


def resolve_dir(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def drop_sources(rows: list[dict], exclude: set[str]) -> list[dict]:
    """Remove rows from ``exclude`` sources and augmented rows derived from them.

    Augmented rows carry ``parent_id`` (str or list); a row is dropped when any
    parent belongs to an excluded source in the same split.
    """
    if not exclude:
        return rows
    bad = {r["id"] for r in rows if r["source"] in exclude}

    def parents(r):
        pid = r.get("parent_id")
        return pid if isinstance(pid, list) else [pid] if pid else []

    return [r for r in rows if r["id"] not in bad and not any(q in bad for q in parents(r))]


def synth_rows(langs: list[str], per_lang: int, corpora: list[Path], seed: int = 0) -> list[dict]:
    """Text-only ``synth_v2`` rows, ``per_lang`` sentences per language taken
    evenly from the ``corpora`` (``{"lang", "text"}`` JSON lines; a corpus
    short of its share leaves the rest to the others). The dataset renders the
    rows at every draw."""
    import json
    import random

    from lr_model.data.dataset import SYNTH_V2

    per_file: list[dict[str, list[str]]] = []
    for path in corpora:
        by: dict[str, list[str]] = {lang: [] for lang in langs}
        if Path(path).exists():
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r["lang"] in by and len(r["text"]) >= 2:
                        by[r["lang"]].append(r["text"])
        per_file.append(by)
    rows = []
    for lang in langs:
        pools = [sorted(set(by[lang])) for by in per_file]
        for i, pool in enumerate(pools):
            random.Random(f"{seed}{lang}{i}").shuffle(pool)
        picked: list[str] = []
        left = sorted(pools, key=len)
        for j, pool in enumerate(left):
            share = (per_lang - len(picked)) // (len(left) - j)
            picked += pool[:share]
        if not picked:
            print(f"synth_v2: no sentences for {lang}", flush=True)
        for i, text in enumerate(picked):
            rid = f"{SYNTH_V2}:{lang}:{i}"
            rows.append(
                {"id": rid, "source": SYNTH_V2, "language": lang, "text": text, "parent_id": rid}
            )
    return rows


def build_datasets(cfg: TrainConfig, splits=("train", "val"), langs: list[str] | None = None):
    from lr_model.data.build_manifest import TARGET_LANGS
    from lr_model.data.cache import cache_dir_for
    from lr_model.data.dataset import ManifestDataset, load_split

    splits_dir = resolve_dir(cfg.data["splits_dir"])
    size = cfg.data.get("image_size", 384)
    page_mode = cfg.data.get("page_mode", "full")
    cache_dir = cache_dir_for(size, page_mode) if cfg.data.get("use_cache", True) else None
    # held-out languages never reach training; lr_model.eval.unseen probes them
    held_out = set(cfg.data.get("exclude_languages", []))
    langs = langs or [
        lang for lang in cfg.data.get("languages") or TARGET_LANGS if lang not in held_out
    ]
    out = {}
    for name in splits:
        rows = drop_sources(
            load_split(splits_dir / f"{name}.jsonl"), set(cfg.data.get("exclude_sources", []))
        )
        # synthetic data: "none" (real only), "mix" (real + synth_v2), "only" (synth_v2),
        # or pre-rendered on disk via ``data.synth_disk`` (fast JPEG loading, 0 CPU render cost)
        synth_disk = cfg.data.get("synth_disk")
        mode = cfg.data.get("synth", "none")
        if name == "train" and synth_disk:
            allowed = set(langs)
            disk_rows = [
                r for r in load_split(resolve_dir(synth_disk)) if r.get("language") in allowed
            ]
            rows = disk_rows if mode == "only" else rows + disk_rows
        elif name == "train" and mode in ("mix", "only"):
            fresh = synth_rows(
                langs,
                cfg.data.get("synth_per_lang", 50000),
                [
                    resolve_dir(c)
                    for c in cfg.data.get("synth_corpus", ["data/corpora/sentences.jsonl"])
                ],
                cfg.seed,
            )
            rows = fresh if mode == "only" else rows + fresh
        cap = cfg.train.get(f"max_{name}_samples")
        if cap:
            rows = rows[:cap]
        out[name] = ManifestDataset(
            rows,
            root=resolve_dir(cfg.data.get("root", "data/processed")),
            image_size=size,
            langs=langs,
            train=(name == "train" and cfg.train.get("augment", True)),
            cache_dir=cache_dir,
            page_mode=page_mode,
            bg_swap_p=cfg.train.get("bg_swap_p", 0.0),
            restyle_p=cfg.train.get("restyle_p", 0.0),
            distort_p=cfg.train.get("distort_p", 0.0),
            mix_p=cfg.train.get("mix_p", 0.0),
            era_swap_p=cfg.train.get("era_swap_p", 0.0),
            cross_source_mix=cfg.train.get("cross_source_mix", False),
            return_ctc_text=bool(name == "train" and cfg.train.get("ctc_weight", 0.0)),
            line_size=cfg.data.get("line_size"),
            bg_dir=resolve_dir(cfg.data.get("bg_dir", "data/processed/backgrounds")),
            font_dirs=[resolve_dir(d) for d in cfg.data.get("font_dirs", [])],
        )
    return out


def make_loader(ds, cfg: TrainConfig, torch, train: bool):
    from torch.utils.data import DataLoader, WeightedRandomSampler

    workers = cfg.train.get("num_workers", 12)
    kw = dict(
        batch_size=cfg.train["batch_size"],
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    if workers > 0:
        kw["prefetch_factor"] = 4
    if not train:
        return DataLoader(ds, shuffle=False, **kw)
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    if cfg.train.get("sampler", "sqrt_inv") == "sqrt_inv":
        w = class_balanced_weights(ds.labels())
        sampler = WeightedRandomSampler(w, num_samples=len(ds), replacement=True, generator=g)
        return DataLoader(ds, sampler=sampler, drop_last=True, **kw)
    return DataLoader(ds, shuffle=True, generator=g, drop_last=True, **kw)


def predict(model, dl, device, torch, amp: bool = True, channels_last: bool = False):
    """Run ``model`` over ``dl`` -> (y_true, y_pred, top3_ok)."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    top3_ok = 0
    use_amp = amp and device == "cuda"
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x).float().cpu()
            y_pred.extend(logits.argmax(1).tolist())
            k = min(3, logits.shape[1])
            top3_ok += (logits.topk(k, dim=1).indices == y.unsqueeze(1)).any(1).sum().item()
            y_true.extend(y.tolist())
    return y_true, y_pred, top3_ok


def save_ckpt(path: Path, model, cfg: TrainConfig, langs: dict, epoch: int, metrics: dict, torch):
    net = getattr(model, "_orig_mod", model)  # unwrap torch.compile
    torch.save(
        {
            "model": net.state_dict(),
            "config": cfg.to_dict(),
            "langs": langs,
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/example.yaml")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None, help="override train.num_workers")
    ap.add_argument("--smoke", action="store_true", help="tiny run: 1 epoch, 512 train samples")
    args = ap.parse_args(argv)

    cfg = TrainConfig.from_yaml(args.config, run_name=args.run_name)
    if args.epochs:
        cfg.train["epochs"] = args.epochs
    if args.workers is not None:
        cfg.train["num_workers"] = args.workers
    if args.smoke:
        cfg.train.update(
            epochs=1, max_train_samples=512, max_val_samples=256, batch_size=32, num_workers=4
        )
        cfg.run_name = (cfg.run_name or "baseline") + "-smoke"

    try:
        import torch
    except ImportError as e:
        raise SystemExit(
            "torch is not installed here — run on the GPU box: 'uv sync --extra dev --extra ml'"
        ) from e

    from lr_model.eval.evaluate import compute_metrics
    from lr_model.models.build import build_model

    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    run_dir = EXPERIMENTS / cfg.run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    ds = build_datasets(cfg)
    train_ds, val_ds = ds["train"], ds["val"]
    langs = train_ds.langs
    cfg.model["num_classes"] = len(langs)
    cfg.model["image_size"] = cfg.data.get("image_size", 384)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (run_dir / "label_map.json").write_text(json.dumps(langs, indent=2), encoding="utf-8")
    print(
        f"train={len(train_ds)} val={len(val_ds)} (dropped unknown-lang rows: "
        f"{train_ds.n_dropped}/{val_ds.n_dropped}) device={device}",
        flush=True,
    )
    train_dl = make_loader(train_ds, cfg, torch, train=True)
    val_dl = make_loader(val_ds, cfg, torch, train=False)

    channels_last = cfg.train.get("channels_last", True) and device == "cuda"
    model = build_model(cfg.model).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train["lr"], weight_decay=cfg.train.get("weight_decay", 1e-4)
    )
    steps_per_epoch = max(len(train_dl), 1)
    total = steps_per_epoch * cfg.train["epochs"]
    warm = int(steps_per_epoch * cfg.train.get("warmup_epochs", 1))

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / max(warm, 1)
        prog = (step - warm) / max(total - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    fwd = torch.compile(model) if cfg.train.get("compile") else model
    use_amp = cfg.train.get("amp", True) and device == "cuda"

    wandb_run = None
    if cfg.wandb:
        import os

        if os.environ.get("WANDB_API_KEY"):
            import wandb

            wandb_run = wandb.init(project="lr-model", name=cfg.run_name, config=cfg.to_dict())

    import torch.nn.functional as F

    best_f1 = -1.0
    metrics_path = run_dir / "metrics.jsonl"
    t0 = time.time()
    log_every = max(steps_per_epoch // 10, 1)
    with metrics_path.open("w", encoding="utf-8") as mf:
        for epoch in range(cfg.train["epochs"]):
            model.train()
            running, seen, te = 0.0, 0, time.time()
            for step, (x, y) in enumerate(train_dl):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                if channels_last:
                    x = x.contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = fwd(x)
                if cfg.train.get("loss", "focal") == "focal":
                    loss = focal_loss(logits, y, gamma=cfg.train.get("focal_gamma", 2.0))
                else:
                    loss = F.cross_entropy(
                        logits.float(), y, label_smoothing=cfg.train.get("label_smoothing", 0.0)
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                running += loss.item()
                seen += y.numel()
                if (step + 1) % log_every == 0:
                    rate = seen / (time.time() - te)
                    eta = (steps_per_epoch - step - 1) * cfg.train["batch_size"] / rate
                    print(
                        f"  ep{epoch} {step + 1}/{steps_per_epoch} loss={running / (step + 1):.4f}"
                        f" {rate:.0f} img/s, epoch ETA {eta / 60:.1f} min",
                        flush=True,
                    )
            train_secs = time.time() - te
            y_true, y_pred, top3 = predict(model, val_dl, device, torch, use_amp, channels_last)
            val = compute_metrics(y_true, y_pred, langs, top3, len(y_true))
            acc = sum(t == p for t, p in zip(y_true, y_pred)) / max(len(y_true), 1)
            rec = {
                "epoch": epoch,
                "train_loss": running / steps_per_epoch,
                "val_acc": round(acc, 4),
                "val_macro_f1": val["macro_f1"],
                "val_top3": val["top3_acc"],
                "lr": sched.get_last_lr()[0],
                "train_img_s": round(seen / max(train_secs, 1e-6), 1),
                "epoch_secs": round(time.time() - te, 1),
                "secs": round(time.time() - t0, 1),
            }
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            print(json.dumps(rec), flush=True)
            if wandb_run:
                wandb_run.log(rec)
            save_ckpt(run_dir / "checkpoints" / "last.pt", model, cfg, langs, epoch, rec, torch)
            if val["macro_f1"] > best_f1:
                best_f1 = val["macro_f1"]
                save_ckpt(run_dir / "checkpoints" / "best.pt", model, cfg, langs, epoch, rec, torch)
    if wandb_run:
        wandb_run.finish()
    print(f"done: best val macro-F1={best_f1:.4f} -> {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
