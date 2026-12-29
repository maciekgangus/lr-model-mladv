"""Build the tables and figures of the v6 data-variant report (A real, B mixed, C synthetic).

Reads ``eval_frozen.json`` (learned prototypes), ``eval_frozen_shots.json``
(few-shot prototypes for every language) and ``metrics.jsonl`` of each run,
and writes ``tables.md``, ``curves.png`` and copies of the confusion matrices
to ``--out``.

    python scripts/report_v6.py --runs A=experiments/v6A_line_cnn B=... --out docs/report_v6
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

VERSIONS = ("clean", "train_aug", "unseen")


def fmt(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=run_dir")
    ap.add_argument("--out", default="docs/report_v6")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = dict(x.split("=", 1) for x in a.runs)
    learned = {n: json.load(open(Path(d) / "eval_frozen.json")) for n, d in runs.items()}
    shots = {n: json.load(open(Path(d) / "eval_frozen_shots.json")) for n, d in runs.items()}
    names = list(runs)
    md = []

    md += ["## Headline: mean accuracy over languages, seen languages only", ""]
    md += ["| run | version | unseen archives | modern lines |", "|---|---|---|---|"]
    for n in names:
        for v in VERSIONS:
            r = learned[n]["versions"][v]
            md.append(
                f"| {n} | {v} | {fmt(r['unseen_archive_seen_only']['macro'])} "
                f"| {fmt(r['modern_seen_only']['macro'])} |"
            )

    md += ["", "## Open set: every language as a 5-shot prototype", ""]
    md += [
        "| run | version | unseen archives | modern lines | unseen languages | known sources | all |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in names:
        for v in VERSIONS:
            r = shots[n]["versions"][v]
            cells = " | ".join(
                fmt(r[k]["macro"])
                for k in ("unseen_archive", "modern", "unseen_lang", "known_source", "all")
            )
            md.append(f"| {n} | {v} | {cells} |")

    for part, title in (
        ("unseen_archive_seen_only", "Per language: unseen archives"),
        ("modern_seen_only", "Per language: modern lines"),
    ):
        langs = sorted(
            {lang for n in names for lang in learned[n]["versions"]["clean"][part]["per_language"]}
        )
        cols = [(n, v) for n in names for v in VERSIONS]
        md += ["", f"## {title} (learned prototypes, seen languages only)", ""]
        md += ["| language | " + " | ".join(f"{n} {v}" for n, v in cols) + " |"]
        md += ["|---" * (len(cols) + 1) + "|"]
        for lang in langs:
            cells = [
                fmt(learned[n]["versions"][v][part]["per_language"].get(lang)) for n, v in cols
            ]
            md.append(f"| {lang} | " + " | ".join(cells) + " |")

    md += ["", "## Per language: unseen languages (5-shot, open set)", ""]
    langs = sorted(shots[names[0]]["versions"]["clean"]["unseen_lang"]["per_language"])
    cols = [(n, v) for n in names for v in VERSIONS]
    md += ["| language | " + " | ".join(f"{n} {v}" for n, v in cols) + " |"]
    md += ["|---" * (len(cols) + 1) + "|"]
    for lang in langs:
        cells = [
            fmt(shots[n]["versions"][v]["unseen_lang"]["per_language"].get(lang)) for n, v in cols
        ]
        md.append(f"| {lang} | " + " | ".join(cells) + " |")

    md += ["", "## Per source (5-shot, open set)", ""]
    keys = sorted({k for n in names for k in shots[n]["versions"]["clean"]["per_source"]})
    md += ["| part / source / language | " + " | ".join(f"{n} {v}" for n, v in cols) + " |"]
    md += ["|---" * (len(cols) + 1) + "|"]
    for k in keys:
        cells = []
        for n, v in cols:
            x = shots[n]["versions"][v]["per_source"].get(k)
            cells.append(fmt(x if not isinstance(x, dict) else x.get("acc")))
        md.append(f"| {k} | " + " | ".join(cells) + " |")

    (out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    for n, d in runs.items():
        for v in ("clean", "unseen"):
            src = Path(d) / f"confusion_frozen_shots_{v}.png"
            if src.exists():
                shutil.copy(src, out / f"confusion_{n}_{v}.png")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for n, d in runs.items():
        m = [json.loads(x) for x in open(Path(d) / "metrics.jsonl")]
        ep = [r["epoch"] + 1 for r in m]
        ax[0].plot(ep, [r["ce"] for r in m], label=n)
        ax[1].plot(ep, [r["supcon"] for r in m], label=n)
        ax[2].plot(ep, [r["val_acc"] for r in m], label=n)
    for axis, title in zip(ax, ("Train cross-entropy", "Train SupCon", "Validation accuracy")):
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=110)


if __name__ == "__main__":
    main()
