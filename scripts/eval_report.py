"""Evaluation report of a trained line model on several eval sets -> ``<run>/eval_report.{json,md}``.

Closed set of the trained languages (held-out languages are probed by
``lr_model.eval.unseen``). Eval sets:

* test: lines of the training sources, never trained on;
* test, clean: test without lines whose image or text also appears in train;
* holdout: whole sources never used in training;
* real handwriting: test + holdout;
* synthetic (with ``--synthetic``): fresh synthetic lines from
  ``lr_model.data.synth --out <dir> --seed <a new seed>``, never trained on;
* full: real handwriting + synthetic.

Per set: accuracy, balanced accuracy (mean per-language accuracy), macro-F1, and
per language accuracy, precision, F1 and the most common mistake.

    .venv/bin/python scripts/eval_report.py --run experiments/v3_line_cnn --synthetic /tmp/synth_test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lr_model.data.dataset import ManifestDataset
from lr_model.models.build import build_model
from lr_model.train.train import TrainConfig, predict, resolve_dir

MIN_TEXT = 8


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", unicodedata.normalize("NFC", text).lower()).strip()


def metrics(truth: list[str], pred: list[str]) -> dict:
    per = {}
    for lang in sorted(set(truth)):
        tp = sum(t == lang and p == lang for t, p in zip(truth, pred))
        fn = sum(t == lang and p != lang for t, p in zip(truth, pred))
        fp = sum(t != lang and p == lang for t, p in zip(truth, pred))
        acc, prec = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
        mistake = Counter(p for t, p in zip(truth, pred) if t == lang and p != lang).most_common(1)
        per[lang] = {
            "n": tp + fn,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "f1": round(2 * prec * acc / max(prec + acc, 1e-9), 4),
            "most_common_mistake": mistake[0] if mistake else None,
        }
    return {
        "n": len(truth),
        "accuracy": round(float(np.mean([t == p for t, p in zip(truth, pred)])), 4),
        "balanced_accuracy": round(float(np.mean([v["accuracy"] for v in per.values()])), 4),
        "macro_f1": round(float(np.mean([v["f1"] for v in per.values()])), 4),
        "per_language": per,
    }


def markdown(run: Path, report: dict) -> str:
    lines = [
        f"# Evaluation report: {run.name}",
        "",
        "Closed set of the trained languages; held-out languages are evaluated separately (few-shot).",
        "",
        "- **accuracy**: share of lines with the right language (dominated by large languages)",
        "- **balanced accuracy**: mean per-language accuracy, i.e. accuracy on a language picked at random",
        "- **macro-F1**: mean F1 over the languages present in the set",
        "",
        "## Summary",
        "",
        "| eval set | lines | accuracy | balanced accuracy | macro-F1 |",
        "|---|---|---|---|---|",
    ]
    for name, m in report.items():
        lines.append(
            f"| {name} | {m['n']:,} | {m['accuracy']:.3f} | {m['balanced_accuracy']:.3f} | {m['macro_f1']:.3f} |"
        )
    for name, m in report.items():
        lines += [
            "",
            f"## Per language: {name}",
            "",
            "| language | lines | accuracy | precision | F1 | most common mistake |",
            "|---|---|---|---|---|---|",
        ]
        for lang, v in m["per_language"].items():
            mc = v["most_common_mistake"]
            lines.append(
                f"| {lang} | {v['n']:,} | {v['accuracy']:.3f} | {v['precision']:.3f} | {v['f1']:.3f} | "
                f"{f'{mc[0]} ({mc[1]})' if mc else '-'} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="experiments/<run_name>")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument(
        "--synthetic", default=None, help="output dir of lr_model.data.synth (fresh seed)"
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    run = Path(args.run)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = torch.load(
        run / "checkpoints" / args.checkpoint, map_location="cpu", weights_only=False
    )
    cfg = TrainConfig(
        **{k: v for k, v in payload["config"].items() if k in TrainConfig.__dataclass_fields__}
    )
    langs = payload["langs"]
    name_of = {v: k for k, v in langs.items()}
    model = build_model({**cfg.model, "pretrained": False}).to(device)
    model.load_state_dict(payload["model"])
    root = resolve_dir(cfg.data["root"])

    def predict_rows(rows: list[dict]) -> list[str]:
        ds = ManifestDataset(
            rows,
            root=root,
            image_size=cfg.data.get("image_size", 384),
            langs=list(langs),
            line_size=cfg.data.get("line_size"),
        )
        assert len(ds.rows) == len(rows), "every row must keep its place"
        _, pred, _ = predict(
            model, DataLoader(ds, batch_size=256, num_workers=args.workers), device, torch
        )
        return [name_of[p] for p in pred]

    split = lambda s: [json.loads(line) for line in open(root / "splits" / f"{s}.jsonl")]  # noqa: E731
    seen = lambda r: r["language"] in langs and r["source"] != "synth"  # noqa: E731
    test, holdout = [r for r in split("test") if seen(r)], [r for r in split("holdout") if seen(r)]
    md5 = lambda rel: hashlib.md5((root / rel).read_bytes()).hexdigest()  # noqa: E731
    train = split("train")
    train_hash = {md5(r["image"]) for r in train}
    train_text = {
        norm(r["text"]) for r in train if r.get("text") and len(norm(r["text"])) >= MIN_TEXT
    }
    clean = [
        md5(r["image"]) not in train_hash and not (r.get("text") and norm(r["text"]) in train_text)
        for r in test
    ]

    p_test, p_hold = predict_rows(test), predict_rows(holdout)
    t_test, t_hold = [r["language"] for r in test], [r["language"] for r in holdout]
    report = {
        "test (seen sources)": metrics(t_test, p_test),
        "test, clean (no duplicate image, no text seen in train)": metrics(
            [t for t, c in zip(t_test, clean) if c], [p for p, c in zip(p_test, clean) if c]
        ),
        "holdout (unseen sources)": metrics(t_hold, p_hold),
        "real handwriting: test + holdout": metrics(t_test + t_hold, p_test + p_hold),
    }
    if args.synthetic:
        syn_dir = Path(args.synthetic)
        synth = [json.loads(line) for line in open(syn_dir / "rows" / "synth.jsonl")]
        synth = [{**r, "image": str(syn_dir / r["image"])} for r in synth if r["language"] in langs]
        t_syn, p_syn = [r["language"] for r in synth], predict_rows(synth)
        report["synthetic test (fresh, never trained on)"] = metrics(t_syn, p_syn)
        report["full: real + synthetic"] = metrics(t_test + t_hold + t_syn, p_test + p_hold + p_syn)

    (run / "eval_report.json").write_text(json.dumps(report, indent=1))
    (run / "eval_report.md").write_text(markdown(run, report))
    for name, m in report.items():
        print(
            f"{name:58} n={m['n']:6} acc={m['accuracy']:.3f} bal={m['balanced_accuracy']:.3f} f1={m['macro_f1']:.3f}"
        )


if __name__ == "__main__":
    main()
