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
  language. Its weight ramps up DANN-style.

    .venv/bin/python -m lr_model.train.train_metric --config configs/metric_hgnetv2.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import Counter, defaultdict

import yaml

from lr_model.train.train import EXPERIMENTS, TrainConfig, build_datasets, save_ckpt


class LangSourceBatchSampler:
    """Yield index batches of ``p_langs`` languages x ``k`` samples, sources interleaved."""

    def __init__(
        self,
        rows: list[dict],
        label_of: dict,
        p_langs: int,
        k: int,
        steps: int,
        seed=0,
        synth_share: float | None = None,
    ):
        """With ``synth_share``, that share of each language's ``k`` samples is
        drawn from its ``synth_v2`` rows and the rest from its real sources."""
        self.p, self.k, self.steps = p_langs, k, steps
        self.n_synth = round(k * synth_share) if synth_share is not None else None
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
                by_src = self.by[lang]
                synth = None
                if self.n_synth is not None:
                    synth = by_src.get("synth_disk") or by_src.get("synth_v2")
                srcs = [
                    v
                    for s, v in by_src.items()
                    if synth is None or s not in ("synth_v2", "synth_disk")
                ]
                self.rng.shuffle(srcs)
                n_synth = self.n_synth if synth and srcs else (self.k if synth else 0)
                for j in range(self.k):
                    pool = synth if j < n_synth else srcs[(j - n_synth) % len(srcs)]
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
    """Dataset wrapper returning (image, label, index[, ctc_text])."""

    def __init__(self, ds):
        self.ds = ds
        self.with_ctc = getattr(ds, "return_ctc_text", False)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        if self.with_ctc:
            x, y, txt = self.ds[i]
            return x, y, i, txt
        x, y = self.ds[i]
        return x, y, i


def build_ctc_vocab(rows: list[dict], max_chars: int = 300) -> dict[str, int]:
    """Top ``max_chars`` characters from training transcriptions (1-indexed; 0 = CTC blank)."""
    counts: Counter[str] = Counter()
    for r in rows:
        txt = (r.get("text") or "").strip()
        if txt:
            counts.update(txt)
    return {ch: idx + 1 for idx, (ch, _) in enumerate(counts.most_common(max_chars))}


def ctc_aux_loss(seq_feat, texts: list[str], ctc_head, vocab: dict[str, int]):
    """Character-level CTC loss on ``seq_feat`` (B, C, T) for samples with intact text."""
    import torch
    import torch.nn.functional as F

    t_steps = seq_feat.shape[2]
    keep_idx, targets, target_lens = [], [], []
    for i, txt in enumerate(texts):
        if not txt:
            continue
        enc = [vocab[ch] for ch in txt if ch in vocab]
        if 2 <= len(enc) <= min(120, t_steps // 2) and len(enc) >= 0.7 * len(txt):
            keep_idx.append(i)
            targets.extend(enc)
            target_lens.append(len(enc))
    if not keep_idx:
        return seq_feat.sum() * 0.0
    sub = seq_feat[keep_idx].float().permute(2, 0, 1)  # (T, B', C)
    log_probs = F.log_softmax(ctc_head(sub), dim=2)
    in_lens = torch.full((len(keep_idx),), t_steps, dtype=torch.long, device=seq_feat.device)
    t_tensor = torch.tensor(targets, dtype=torch.long, device=seq_feat.device)
    t_lens = torch.tensor(target_lens, dtype=torch.long, device=seq_feat.device)
    return F.ctc_loss(log_probs, t_tensor, in_lens, t_lens, blank=0, zero_infinity=True)


def update_ema(ema_model, model, decay: float, step: int | None = None) -> None:
    import torch

    d = min(decay, (1 + step) / (10 + step)) if step is not None else decay
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1.0 - d)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/metric_hgnetv2.yaml")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override a config value with a YAML value, e.g. train.mix_p=0.5 (repeatable)",
    )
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
    for item in args.set:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        getattr(cfg, section)[name] = yaml.safe_load(value)

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from lr_model.eval.evaluate import compute_metrics
    from lr_model.models.build import build_model
    from lr_model.models.metric import arcface_logits, cross_source_supcon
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
    sampler = LangSourceBatchSampler(
        train_ds.rows, langs, p, k, steps, cfg.seed, t.get("synth_share")
    )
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
    # optional auxiliary CTC head (training only, dropped at inference -> 0 overhead)
    w_ctc = t.get("ctc_weight", 0.0)
    ctc_vocab = build_ctc_vocab(train_ds.rows, t.get("ctc_vocab_size", 300)) if w_ctc else {}
    ctc_head = None
    if w_ctc:
        assert hasattr(model.net.backbone, "forward_seq"), (
            "ctc_weight requires backbone.forward_seq"
        )
        seq_c = model.net.backbone.attn[0].in_channels
        ctc_head = torch.nn.Sequential(
            torch.nn.Linear(seq_c, seq_c),
            torch.nn.GELU(),
            torch.nn.Linear(seq_c, len(ctc_vocab) + 1),
        ).to(device)
        # Bias blank token (0) positive at init so initial CTC loss is ~10 instead of ~100
        with torch.no_grad():
            ctc_head[-1].bias[0] = 2.0
    ema_decay = t.get("ema_decay", 0.0)
    ema_model = copy.deepcopy(model).eval() if ema_decay else None
    if ema_model is not None:
        for q in ema_model.parameters():
            q.requires_grad_(False)
    # optional frozen teacher for Knowledge Distillation (embedding + logit KL)
    teacher = None
    w_kd_emb = float(t.get("kd_emb_weight", 0.0))
    w_kd_logit = float(t.get("kd_logit_weight", 0.0))
    kd_temp = float(t.get("kd_temp", 2.0))
    teacher_ckpt = t.get("teacher_ckpt")
    if teacher_ckpt and (w_kd_emb > 0 or w_kd_logit > 0):
        t_payload = torch.load(teacher_ckpt, map_location="cpu", weights_only=False)
        t_cfg = t_payload["config"]["model"]
        teacher = build_model({**t_cfg, "num_classes": len(langs), "pretrained": False}).to(device)
        teacher.load_state_dict(t_payload["model"])
        teacher.eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
    print(
        f"source adversary weight={w_adv}, multi-source languages={int(multi.sum())}, "
        f"ctc_weight={w_ctc} (vocab={len(ctc_vocab)}), ema_decay={ema_decay}, "
        f"kd_emb={w_kd_emb}, kd_logit={w_kd_logit} (T={kd_temp})",
        flush=True,
    )
    head_params = list(model.net.proj.parameters()) + [model.net.prototypes]
    head_ids = {id(q) for q in head_params}
    body = [q for q in model.parameters() if id(q) not in head_ids]
    opt_groups = [
        {"params": body, "lr": t["lr"]},
        {"params": head_params, "lr": t["lr"] * 10},
        {"params": list(adv_head.parameters()), "lr": t["lr"] * 10},
    ]
    if ctc_head is not None:
        opt_groups.append({"params": list(ctc_head.parameters()), "lr": t["lr"] * 10})
    opt = torch.optim.AdamW(opt_groups, weight_decay=t.get("weight_decay", 0.05))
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
    label_smooth = float(t.get("label_smoothing", 0.0))
    use_amp = t.get("amp", True) and device == "cuda"
    best_f1, t0 = -1.0, time.time()
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as mf:
        for epoch in range(t["epochs"]):
            model.train()
            adv_head.train()
            if ctc_head is not None:
                ctc_head.train()
            run_ce = run_sc = run_adv = run_ctc = 0.0
            te = time.time()
            for step, batch in enumerate(train_dl):
                if ctc_head is not None:
                    x, y, idx, ctc_texts = batch
                else:
                    x, y, idx = batch
                    ctc_texts = None
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                src = row_src[idx].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    inp = (x.float() - model.mean) / model.std
                    if ctc_head is not None:
                        feats, seq_feat = model.net.backbone.forward_seq(inp)
                    else:
                        feats, seq_feat = model.net.backbone(inp), None
                z = F.normalize(model.net.proj(feats.float()), dim=1)
                gstep = epoch * steps + step
                m = margin * min(1.0, gstep / margin_warm) if margin_warm else margin
                ce = F.cross_entropy(
                    arcface_logits(model.net.cosine(z), y, m, scale),
                    y,
                    label_smoothing=label_smooth,
                )
                sc = cross_source_supcon(z, y, src, temp)
                loss = ce + w_sup * sc
                if teacher is not None:
                    with (
                        torch.no_grad(),
                        torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp),
                    ):
                        t_inp = (x.float() - teacher.mean) / teacher.std
                        z_t = teacher.net.embed(t_inp).float()
                        logits_t = teacher.net.scale * teacher.net.cosine(z_t)
                    if w_kd_emb > 0:
                        kd_emb = (1.0 - (z * z_t).sum(dim=1)).mean()
                        loss = loss + w_kd_emb * kd_emb
                    if w_kd_logit > 0:
                        logits_s = scale * model.net.cosine(z)
                        kd_logit = F.kl_div(
                            F.log_softmax(logits_s / kd_temp, dim=1),
                            F.softmax(logits_t / kd_temp, dim=1),
                            reduction="batchmean",
                        ) * (kd_temp ** 2)
                        loss = loss + w_kd_logit * kd_logit
                if ctc_head is not None and ctc_texts is not None:
                    ctc = ctc_aux_loss(seq_feat, list(ctc_texts), ctc_head, ctc_vocab)
                    loss = loss + w_ctc * ctc
                    run_ctc += ctc.item()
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
                if t.get("grad_clip"):
                    all_p = list(model.parameters()) + list(adv_head.parameters())
                    if ctc_head is not None:
                        all_p += list(ctc_head.parameters())
                    torch.nn.utils.clip_grad_norm_(all_p, t["grad_clip"])
                opt.step()
                if ema_model is not None:
                    update_ema(ema_model, model, ema_decay, gstep)
                sched.step()
                run_ce += ce.item()
                run_sc += sc.item()
                if (step + 1) % max(steps // 10, 1) == 0:
                    print(
                        f"  ep{epoch} {step + 1}/{steps} ce={run_ce / (step + 1):.4f} "
                        f"supcon={run_sc / (step + 1):.4f} adv={run_adv / (step + 1):.4f} "
                        f"ctc={run_ctc / (step + 1):.4f} "
                        f"{(step + 1) * p * k / (time.time() - te):.0f} img/s",
                        flush=True,
                    )
            eval_model = ema_model if ema_model is not None else model
            y_true, y_pred, top3 = predict(eval_model, val_dl, device, torch, use_amp)
            val = compute_metrics(y_true, y_pred, langs, top3, len(y_true))
            rec = {
                "epoch": epoch,
                "ce": round(run_ce / steps, 4),
                "supcon": round(run_sc / steps, 4),
                "ctc": round(run_ctc / steps, 4),
                "val_acc": round(sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true), 4),
                "val_macro_f1": val["macro_f1"],
                "epoch_secs": round(time.time() - te, 1),
                "secs": round(time.time() - t0, 1),
            }
            print(json.dumps(rec), flush=True)
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            save_ckpt(
                run_dir / "checkpoints" / "last.pt", eval_model, cfg, langs, epoch, rec, torch
            )
            if val["macro_f1"] > best_f1:
                best_f1 = val["macro_f1"]
                save_ckpt(
                    run_dir / "checkpoints" / "best.pt", eval_model, cfg, langs, epoch, rec, torch
                )
    print(f"done: best val macro-F1={best_f1:.4f} -> {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
