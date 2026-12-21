"""Train :class:`lr_model.models.metric.MetricNet` (ArcFace prototypes + cross-source SupCon).

Same data pipeline, splits, cache and checkpoint format as
:mod:`lr_model.train.train`, so ``lr_model.eval.evaluate`` works unchanged
(the checkpoint's ``config.model.name`` is ``metric``). Differences:

* batches are P languages x K samples, the K spread round-robin over that
  language's sources, so cross-source positive pairs exist whenever a language
  has more than one source;
* loss = CE on ArcFace-margin cosine logits + ``supcon_weight`` x
  :func:`cross_source_supcon` on the embeddings;
* optional ``adv_weight``: a source classifier behind a gradient-reversal layer
  that guesses the source among the sources of the sample's language (only
  multi-source languages), so the embedding loses dataset identity but keeps
  language. Its weight ramps up DANN-style;
* optional ``loss: protonet``: prototypes are means of half of each language's
  block instead of learned ArcFace prototypes (``cross_source_episodes`` builds
  them from one source and queries with the others).

    .venv/bin/python -m lr_model.train.train_metric --config configs/metric_hgnetv2.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict

from lr_model.train.train import EXPERIMENTS, TrainConfig, build_datasets, save_ckpt


class LangSourceBatchSampler:
    """Yield index batches of ``p_langs`` languages x ``k`` samples, sources interleaved.

    With ``split_sources`` the first half of a block comes from one source and the
    second half from the others (cross-source ProtoNet episodes).
    """

    def __init__(
        self,
        rows: list[dict],
        label_of: dict,
        p_langs: int,
        k: int,
        steps: int,
        seed=0,
        split_sources: bool = False,
    ):
        self.p, self.k, self.steps, self.split = p_langs, k, steps, split_sources
        self.rng = random.Random(seed)
        by: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i, r in enumerate(rows):
            by[label_of[r["language"]]][r["source"]].append(i)
        self.by = {lang: dict(srcs) for lang, srcs in by.items()}
        self.langs = sorted(self.by)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            batch: list[int] = []
            for lang in self.rng.sample(self.langs, min(self.p, len(self.langs))):
                srcs = list(self.by[lang].values())
                self.rng.shuffle(srcs)
                half = self.k // 2
                for j in range(self.k):
                    if self.split and len(srcs) > 1:
                        pool = srcs[0] if j < half else srcs[1 + (j - half) % (len(srcs) - 1)]
                    else:
                        pool = srcs[j % len(srcs)]
                    batch.append(pool[self.rng.randrange(len(pool))])
            yield batch


class _GradReverse:
    """Identity forward, gradient times ``-lam`` backward (built lazily on torch)."""

    fn = None

    @classmethod
    def apply(cls, x, lam):
        import torch

        if cls.fn is None:

            class _F(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x, lam):
                    ctx.lam = lam
                    return x.view_as(x)

                @staticmethod
                def backward(ctx, g):
                    return -ctx.lam * g, None

            cls.fn = _F
        return cls.fn.apply(x, lam)


def same_language_source_mask(rows: list[dict], label_of: dict, src_ids: dict):
    """Bool tensor [n_langs, n_sources]: which sources belong to each language."""
    import torch

    mask = torch.zeros(max(label_of.values()) + 1, len(src_ids), dtype=torch.bool)
    for r in rows:
        mask[label_of[r["language"]], src_ids[r["source"]]] = True
    return mask


class _WithIndex:
    """Dataset wrapper returning (image, label, index)."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, y, i


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/metric_hgnetv2.yaml")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    cfg = TrainConfig.from_yaml(args.config)
    if args.run_name:
        cfg.run_name = args.run_name
    if args.epochs:
        cfg.train["epochs"] = args.epochs
    if args.workers is not None:
        cfg.train["num_workers"] = args.workers
    if args.lr:
        cfg.train["lr"] = args.lr

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from lr_model.eval.evaluate import compute_metrics
    from lr_model.models.build import build_model
    from lr_model.models.metric import (
        arcface_logits,
        cross_source_supcon,
        ema_prototypes,
        protonet_loss,
    )
    from lr_model.train.train import make_loader, predict

    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = build_datasets(cfg, splits=("train", "val"))
    train_ds, val_ds = ds["train"], ds["val"]
    langs = train_ds.langs
    cfg.model["num_classes"] = len(langs)
    src_ids = {s: i for i, s in enumerate(sorted({r["source"] for r in train_ds.rows}))}
    row_src = torch.tensor([src_ids[r["source"]] for r in train_ds.rows])
    t = cfg.train
    p, k = t.get("p_langs", 16), t.get("k_per_lang", 8)
    steps = t.get("steps_per_epoch") or len(train_ds) // (p * k)
    if args.smoke:
        steps, t["epochs"] = 20, 1
        cfg.run_name += "-smoke"
    xsrc = t.get("cross_source_episodes", False)
    sampler = LangSourceBatchSampler(train_ds.rows, langs, p, k, steps, cfg.seed, xsrc)
    workers = t.get("num_workers", 8)
    train_dl = DataLoader(
        _WithIndex(train_ds),
        batch_sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers else None,
    )
    val_dl = make_loader(val_ds, cfg, torch, train=False)

    run_dir = EXPERIMENTS / cfg.run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (run_dir / "label_map.json").write_text(json.dumps(langs, indent=2), encoding="utf-8")
    print(
        f"train={len(train_ds)} val={len(val_ds)} sources={len(src_ids)} "
        f"batch={p}x{k} steps/epoch={steps} device={device}",
        flush=True,
    )

    model = build_model(cfg.model).to(device)
    # source adversary: guess the source among the sources of the sample's own
    # language; the reversed gradient strips dataset identity from the embedding
    w_adv = t.get("adv_weight", 0.0)
    lang_src = same_language_source_mask(train_ds.rows, langs, src_ids).to(device)
    multi = lang_src.sum(1) > 1  # languages with more than one source
    adv_head = torch.nn.Sequential(
        torch.nn.Linear(model.net.prototypes.shape[1], 256),
        torch.nn.GELU(),
        torch.nn.Linear(256, len(src_ids)),
    ).to(device)
    print(f"source adversary weight={w_adv}, multi-source languages={int(multi.sum())}", flush=True)
    head_params = list(model.net.proj.parameters()) + [model.net.prototypes]
    head_ids = {id(q) for q in head_params}
    body = [q for q in model.parameters() if id(q) not in head_ids]
    opt = torch.optim.AdamW(
        [
            {"params": body, "lr": t["lr"]},
            {"params": head_params, "lr": t["lr"] * 10},
            {"params": list(adv_head.parameters()), "lr": t["lr"] * 10},
        ],
        weight_decay=t.get("weight_decay", 0.05),
    )
    total, warm = steps * t["epochs"], int(steps * t.get("warmup_epochs", 1))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / max(warm, 1)
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * min((s - warm) / max(total - warm, 1), 1.0)))
        ),
    )
    margin, scale = t.get("margin", 0.2), model.net.scale
    # from scratch, a full margin on near-identical initial embeddings can
    # collapse them; ramp it up linearly over margin_warmup_epochs (0 = off)
    margin_warm = int(steps * t.get("margin_warmup_epochs", 0))
    w_sup, temp = t.get("supcon_weight", 0.5), t.get("temperature", 0.1)
    # train.loss is inherited from the classifier defaults (ce/focal), so anything
    # but "protonet" keeps the ArcFace loss
    loss_kind = "protonet" if t.get("loss") == "protonet" else "arcface"
    if loss_kind == "protonet" and k < 2:
        raise SystemExit("protonet needs k_per_lang >= 2")
    print(f"loss={loss_kind} supcon_weight={w_sup} cross_source_episodes={xsrc}", flush=True)
    use_amp = t.get("amp", True) and device == "cuda"
    best_f1, t0 = -1.0, time.time()
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as mf:
        for epoch in range(t["epochs"]):
            model.train()
            adv_head.train()
            run_ce = run_sc = run_adv = 0.0
            te = time.time()
            for step, (x, y, idx) in enumerate(train_dl):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                src = row_src[idx].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    feats = model.net.backbone((x.float() - model.mean) / model.std)
                z = F.normalize(model.net.proj(feats.float()), dim=1)
                gstep = epoch * steps + step
                if loss_kind == "protonet":
                    ce = protonet_loss(z, k, scale)
                    ema_prototypes(model.net.prototypes, z.detach(), y, k)
                else:
                    m = margin * min(1.0, gstep / margin_warm) if margin_warm else margin
                    ce = F.cross_entropy(arcface_logits(model.net.cosine(z), y, m, scale), y)
                sc = cross_source_supcon(z, y, src, temp) if w_sup else ce * 0.0
                loss = ce + w_sup * sc
                if w_adv:
                    prog = (epoch * steps + step) / max(total, 1)
                    lam = 2.0 / (1.0 + math.exp(-10 * prog)) - 1.0  # DANN ramp 0 -> 1
                    keep = multi[y]
                    if keep.any():
                        logits = adv_head(_GradReverse.apply(z[keep], lam))
                        logits = logits.masked_fill(~lang_src[y[keep]], -1e4)
                        adv = F.cross_entropy(logits, src[keep])
                        loss = loss + w_adv * adv
                        run_adv += adv.item()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                run_ce += ce.item()
                run_sc += sc.item()
                if (step + 1) % max(steps // 10, 1) == 0:
                    print(
                        f"  ep{epoch} {step + 1}/{steps} ce={run_ce / (step + 1):.4f} "
                        f"supcon={run_sc / (step + 1):.4f} adv={run_adv / (step + 1):.4f} "
                        f"{(step + 1) * p * k / (time.time() - te):.0f} img/s",
                        flush=True,
                    )
            y_true, y_pred, top3 = predict(model, val_dl, device, torch, use_amp)
            val = compute_metrics(y_true, y_pred, langs, top3, len(y_true))
            rec = {
                "epoch": epoch,
                "ce": round(run_ce / steps, 4),
                "supcon": round(run_sc / steps, 4),
                "val_acc": round(sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true), 4),
                "val_macro_f1": val["macro_f1"],
                "epoch_secs": round(time.time() - te, 1),
                "secs": round(time.time() - t0, 1),
            }
            print(json.dumps(rec), flush=True)
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            save_ckpt(run_dir / "checkpoints" / "last.pt", model, cfg, langs, epoch, rec, torch)
            if val["macro_f1"] > best_f1:
                best_f1 = val["macro_f1"]
                save_ckpt(run_dir / "checkpoints" / "best.pt", model, cfg, langs, epoch, rec, torch)
    print(f"done: best val macro-F1={best_f1:.4f} -> {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
