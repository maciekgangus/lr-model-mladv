"""Report figures (PNG, English labels) for one or more training runs.

Runs are given oldest first as ``label=experiments/<run>``; the last one is the
main run. Inputs per run, each figure is skipped when its input is missing:

* ``metrics.jsonl`` (training) and ``logs/train_<run>.log`` -> training curves
* ``eval_test.json`` (lr_model.eval.evaluate) of the first and last run -> F1 per language
* ``eval_unseen.json`` (lr_model.eval.unseen) -> few-shot on held-out languages
* ``eval_report.json`` (scripts/eval_report.py) of the last run -> summary and per-language tables
* ``latent.json`` (scripts/latent_embed.py) of the last run -> t-SNE and centroid similarity
* ``--leak`` (scripts/leak_audit.py) -> leak audit table

    .venv/bin/python scripts/figures.py --runs "v1: simple CNN=experiments/v1_simple_cnn" \\
        "v2: line CNN=experiments/v2_line_cnn" "v3: line CNN + new data (pt, ko)=experiments/v3_line_cnn" \\
        --leak data/lines_v2/splits/leak_audit.json --out docs/img/plots
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, GREY = "#1f6fd1", "#e8590c", "#9e9e9e"
TRAFFIC = LinearSegmentedColormap.from_list("traffic", ["#f4a3a3", "#fbe7a1", "#b9e4c0"])
SCRIPT_OF = {
    "ru": "Cyrillic",
    "uk": "Cyrillic",
    "el": "Greek",
    "ar": "Arabic",
    "he": "Hebrew",
    "hi": "Devanagari",
    "th": "Thai",
    "zh": "Han / kana",
    "ja": "Han / kana",
    "ko": "Hangul",
}
SCRIPT_COLOUR = {
    "Latin": BLUE,
    "Cyrillic": ORANGE,
    "Greek": "#12a37a",
    "Arabic": "#0b2e5c",
    "Hebrew": "#d6336c",
    "Devanagari": "#2b8a3e",
    "Thai": "#5f3dc4",
    "Han / kana": "#e03131",
    "Hangul": GREY,
}
# languages grouped by script: Latin, Cyrillic, then one script each
ORDER = [
    "da",
    "de",
    "en",
    "es",
    "et",
    "fr",
    "nl",
    "pt",
    "sv",
    "vi",
    "ru",
    "uk",
    "el",
    "ar",
    "he",
    "hi",
    "th",
    "zh",
    "ja",
    "ko",
]


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def run_colours(n: int) -> list[tuple[str, float]]:
    """(colour, line width) per run: the oldest grey, the newest strong blue."""
    if n == 1:
        return [(BLUE, 2.2)]
    return [(GREY, 1.6)] + [("#90b8ee", 1.8)] * (n - 2) + [(BLUE, 2.2)]


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", out / name)


def training_curves(runs, out: Path) -> None:
    panels = [
        ("val_acc", "Val accuracy", (0, 1)),
        ("val_macro_f1", "Val macro-F1", (0, 1)),
        ("ce", "Training loss: CE with ArcFace margin", None),
        ("supcon", "Training loss: cross-source SupCon", None),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    for (label, run), (c, lw) in zip(runs, run_colours(len(runs))):
        if not (run / "metrics.jsonl").exists():
            continue
        m = [json.loads(line) for line in open(run / "metrics.jsonl")]
        best = max(m, key=lambda r: r["val_macro_f1"])
        for ax, (key, title, ylim) in zip(axs.flat, panels):
            ax.plot([r["epoch"] + 1 for r in m], [r[key] for r in m], color=c, lw=lw, label=label)
            ax.scatter([best["epoch"] + 1], [best[key]], color=c, s=28, zorder=3, edgecolor="white")
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_xlabel("epoch")
            if ylim:
                ax.set_ylim(*ylim)
    axs.flat[0].legend(frameon=False, loc="lower right")
    fig.suptitle(
        "Training curves (dot = checkpoint selected by val macro-F1)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, out, "01_training_curves.png")


def step_losses(runs, logs: Path, out: Path) -> None:
    pattern = re.compile(r"ep(\d+) (\d+)/(\d+) ce=([\d.]+) supcon=([\d.]+)")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    drawn = False
    for (label, run), (c, lw) in zip(runs, run_colours(len(runs))):
        log = logs / f"train_{run.name}.log"
        if not log.exists():
            continue
        pts = [
            (int(e) + int(s) / int(n), float(ce), float(sc))
            for e, s, n, ce, sc in pattern.findall(log.read_text())
        ]
        axs[0].plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=lw * 0.7, label=label)
        axs[1].plot([p[0] for p in pts], [p[2] for p in pts], color=c, lw=lw * 0.7)
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    axs[0].set_title("CE (ArcFace), running mean within an epoch", loc="left", fontweight="bold")
    axs[1].set_title("SupCon, running mean within an epoch", loc="left", fontweight="bold")
    for ax in axs:
        ax.set_xlabel("epoch")
    axs[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "02_loss_every_logged_step.png")


def f1_per_language(runs, out: Path) -> None:
    first, last = load(runs[0][1] / "eval_test.json"), load(runs[-1][1] / "eval_test.json")
    if not first or not last or len(runs) < 2:
        return
    langs = [
        lang
        for lang in ORDER
        if lang in last["per_language"] and last["per_language"][lang]["support"]
    ][::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, lang in enumerate(langs):
        a, b = first["per_language"].get(lang, {}).get("f1", 0.0), last["per_language"][lang]["f1"]
        ax.plot([a, b], [i, i], color="#cfcfcf", lw=2, zorder=1)
        ax.scatter([a], [i], color=GREY, s=40, zorder=2, label=runs[0][0] if i == 0 else None)
        ax.scatter([b], [i], color=BLUE, s=40, zorder=3, label=runs[-1][0] if i == 0 else None)
        ax.text(1.03, i, f"{b:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(langs)), langs)
    ax.set_xlim(-0.02, 1.1)
    ax.set_xlabel("test F1")
    ax.set_title("Per-language F1 on test", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, out, "03_f1_per_language.png")


def latent(run: Path, out: Path) -> None:
    d = load(run / "latent.json")
    if not d:
        return
    held = set(d["held"])
    script = lambda lang: SCRIPT_OF.get(lang, "Latin")  # noqa: E731
    fig, ax = plt.subplots(figsize=(10, 9))
    for name, c in SCRIPT_COLOUR.items():
        for is_held in (False, True):
            pts = [p for p in d["points"] if script(p["l"]) == name and (p["l"] in held) == is_held]
            if pts:
                ax.scatter(
                    [p["x"] for p in pts],
                    [-p["y"] for p in pts],
                    s=40 if is_held else 14,
                    facecolors="none" if is_held else c,
                    edgecolors=c,
                    linewidths=1.2 if is_held else 0,
                    alpha=0.9 if is_held else 0.6,
                    label=None if is_held else name,
                )
    # labels of crowded clusters are pushed out with a leader line
    offsets = {
        "ru": (-40, -4),
        "uk": (40, -4),
        "et": (-45, -25),
        "nl": (-60, 35),
        "da": (15, 35),
        "vi": (-45, -25),
        "th": (40, 25),
    }
    for lang in sorted({p["l"] for p in d["points"]}):
        mine = [p for p in d["points"] if p["l"] == lang]
        xy = (np.median([p["x"] for p in mine]), -np.median([p["y"] for p in mine]))
        off = offsets.get(lang)
        ax.annotate(
            lang + ("*" if lang in held else ""),
            xy,
            xytext=off or (6, 6),
            textcoords="offset points",
            fontweight="bold",
            ha="right" if off and off[0] < 0 else "left",
            arrowprops={"arrowstyle": "-", "color": "#666", "lw": 0.8} if off else None,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    ax.set_title(
        f"Latent space of {run.name} (t-SNE)\nreal lines only; hollow circles and * = languages held out from training",
        loc="left",
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, out, "04_latent_tsne.png")

    order = [lang for lang in ORDER if lang in d["langs"]]
    idx = {lang: i for i, lang in enumerate(d["langs"])}
    sim = np.array([[d["cos"][idx[a]][idx[b]] for b in order] for a in order])
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(sim, cmap="Blues", vmin=0.15, vmax=1)
    ax.grid(False)
    names = [lang + ("*" if lang in held else "") for lang in order]
    ax.set_xticks(range(len(order)), names)
    ax.set_yticks(range(len(order)), names)
    for i in range(len(order)):
        for j in range(len(order)):
            if i != j and sim[i, j] >= 0.6:
                ax.text(
                    j,
                    i,
                    f"{sim[i, j]:.2f}"[1:],
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if sim[i, j] > 0.8 else "black",
                )
    fig.colorbar(im, fraction=0.046, pad=0.04, label="cosine similarity of language centroids")
    ax.set_title(
        f"Language centroid similarity ({run.name}); * = held out", loc="left", fontweight="bold"
    )
    fig.tight_layout()
    save(fig, out, "05_centroid_cosine.png")


def table_png(
    out: Path, name: str, title: str, header, rows, widths, colour_cols=(), note=None
) -> None:
    fig, ax = plt.subplots(figsize=(sum(widths) + 0.4, 0.33 * (len(rows) + 1) + 0.55))
    ax.axis("off")
    t = ax.table(
        cellText=rows,
        colLabels=header,
        colWidths=[w / sum(widths) for w in widths],
        loc="upper center",
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.55)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#dddddd")
        cell.PAD = 0.03
        if r == 0:
            cell.set_facecolor(BLUE)
            cell.set_text_props(color="white", fontweight="bold")
            continue
        if c == 0:
            cell._loc = "left"
            cell.get_text().set_horizontalalignment("left")
        if c in colour_cols:
            try:
                cell.set_facecolor(TRAFFIC(float(rows[r - 1][c])))
            except ValueError:
                pass
        elif r % 2 == 0:
            cell.set_facecolor("#f7f9fc")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=12)
    fig.tight_layout()
    if note:  # right under the table
        fig.canvas.draw()
        bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.text(
            bb.x0, bb.y0 - 0.02, note, fontsize=8.5, color="#555555", ha="left", va="top", wrap=True
        )
    save(fig, out, name)


def report_figures(run: Path, out: Path) -> None:
    rep = load(run / "eval_report.json")
    if not rep:
        return
    rows = [
        [
            k,
            f"{m['n']:,}",
            f"{m['accuracy']:.3f}",
            f"{m['balanced_accuracy']:.3f}",
            f"{m['macro_f1']:.3f}",
        ]
        for k, m in rep.items()
    ]
    table_png(
        out,
        "07_eval_summary.png",
        f"{run.name}: evaluation summary",
        ["eval set", "lines", "accuracy", "balanced accuracy", "macro-F1"],
        rows,
        [5.2, 0.9, 1.0, 1.5, 1.0],
        colour_cols=(2, 3, 4),
        note="balanced accuracy = mean per-language accuracy (accuracy on a language picked at random). "
        "Test shares sources and most likely writers with training; holdout sources were never seen in training.",
    )

    sets = list(rep)
    langs = [lang for lang in ORDER if any(lang in rep[s]["per_language"] for s in sets)]
    acc = np.array(
        [
            [rep[s]["per_language"].get(lang, {}).get("accuracy", np.nan) for s in sets]
            for lang in langs
        ]
    )
    n = np.array(
        [[rep[s]["per_language"].get(lang, {}).get("n", 0) for s in sets] for lang in langs]
    )
    fig, ax = plt.subplots(figsize=(1.6 * len(sets) + 1.5, 0.48 * len(langs) + 1.2))
    ax.imshow(np.where(np.isnan(acc), np.nan, acc), cmap=TRAFFIC, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i in range(len(langs)):
        for j in range(len(sets)):
            text = "-" if np.isnan(acc[i, j]) else f"{acc[i, j]:.2f}\n(n={int(n[i, j]):,})"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5)
    ax.set_xticks(
        range(len(sets)), [s.split(" (")[0].split(":")[0] for s in sets], rotation=20, ha="right"
    )
    ax.set_yticks(range(len(langs)), langs)
    ax.set_title(
        "Per-language accuracy on each eval set (- = language not in that set)",
        loc="left",
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, out, "08_per_language_accuracy_table.png")

    for k, m in rep.items():
        rows = []
        for lang, v in m["per_language"].items():
            mc = v["most_common_mistake"]
            rows.append(
                [
                    lang,
                    f"{v['n']:,}",
                    f"{v['accuracy']:.3f}",
                    f"{v['precision']:.3f}",
                    f"{v['f1']:.3f}",
                    f"{mc[0]} ({mc[1]})" if mc else "-",
                ]
            )
        slug = re.sub(r"[^a-z]+", "_", k.split(" (")[0].split(":")[0].lower()).strip("_")
        table_png(
            out,
            f"09_per_language_{slug}.png",
            f"Per language: {k}",
            ["language", "lines", "accuracy", "precision", "F1", "most common mistake"],
            rows,
            [1.0, 0.9, 1.0, 1.0, 0.8, 1.8],
            colour_cols=(2, 3, 4),
            note=f"{m['n']:,} lines; accuracy {m['accuracy']:.3f}, balanced accuracy {m['balanced_accuracy']:.3f}, "
            f"macro-F1 {m['macro_f1']:.3f}",
        )


def leak_table(path: Path, out: Path) -> None:
    a = load(path)
    if not a:
        return
    test = a["test"]
    shared = ", ".join(
        f"{s} {v['shared'] / v['with_text']:.0%}"
        for s, v in sorted(
            test["text_also_in_train"].items(), key=lambda kv: -kv[1]["shared"] / kv[1]["with_text"]
        )[:3]
    )
    rows = [
        [
            "synthetic lines in val / test / holdout",
            str(a["synthetic_outside_train"]),
            "synthetic text is train-only",
        ],
        [
            "test lines whose source page is in train",
            str(test["page_also_in_train"]),
            "lines inherit the split of their page",
        ],
        [
            "test images identical to a train image",
            str(sum(test["identical_image_in_train"].values())),
            ", ".join(f"{k} {v}" for k, v in test["identical_image_in_train"].items()) or "-",
        ],
        ["test lines whose text is also in train", "see note", f"highest: {shared}"],
        ["same writer in train and test", "not measurable", "line sources have no writer ids"],
    ]
    table_png(
        out,
        "10_leak_audit.png",
        "Leak audit of the line-dataset splits",
        ["check", "result", "note"],
        rows,
        [3.4, 1.4, 6.2],
        note="Identical images and shared text are counted over all languages, held-out ones included.",
    )


def unseen(runs, out: Path) -> None:
    data = [
        (label, load(run / "eval_unseen.json"), c)
        for (label, run), (c, _) in zip(runs, run_colours(len(runs)))
    ]
    data = [d for d in data if d[1]]
    if not data:
        return
    held = data[-1][1]["unseen_languages"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    for label, u, c in data:
        fs = u["few_shot"]
        axs[0].plot(
            [1, 5, 20],
            [fs["k1_xsrc"]["acc"], fs["k5_xsrc"]["acc"], fs["k20_xsrc"]["acc"]],
            marker="o",
            color=c,
            lw=2,
            label=label,
        )
    chance = 1 / len(held)
    axs[0].axhline(chance, color="#888", ls="--", lw=1)
    axs[0].text(20, chance + 0.015, f"chance (1/{len(held)})", ha="right", color="#666", fontsize=9)
    axs[0].set_xscale("log")
    axs[0].set_xticks([1, 5, 20], ["1", "5", "20"])
    axs[0].set_ylim(0, 1)
    axs[0].set_xlabel(
        "labelled examples per unseen language (from another source than the queries where one exists)"
    )
    axs[0].set_ylabel(f"{len(held)}-way accuracy ({' / '.join(held)})")
    axs[0].legend(frameon=False, loc="lower right")
    axs[0].set_title(
        "Few-shot ID of languages never seen in training", loc="left", fontweight="bold"
    )
    w = 0.8 / len(data)
    for k, (label, u, c) in enumerate(data):
        rec = u["few_shot"]["k5_xsrc"]["per_language_recall"]
        axs[1].bar(
            [i + (k - (len(data) - 1) / 2) * w for i in range(len(held))],
            [rec[lang] for lang in held],
            w,
            color=c,
        )
    axs[1].set_xticks(range(len(held)), held)
    axs[1].set_ylim(0, 1)
    axs[1].set_ylabel("accuracy per unseen language, 5 examples")
    axs[1].set_title("Per held-out language (5-shot)", loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, out, "11_unseen_languages_few_shot.png")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--runs", nargs="+", required=True, help="label=experiments/<run>, oldest first"
    )
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--leak", default=None, help="leak_audit.json from scripts/leak_audit.py")
    ap.add_argument("--out", default="docs/img/plots")
    args = ap.parse_args()
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )
    runs = [(label, Path(path)) for label, path in (r.split("=", 1) for r in args.runs)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    training_curves(runs, out)
    step_losses(runs, Path(args.logs), out)
    f1_per_language(runs, out)
    latent(runs[-1][1], out)
    report_figures(runs[-1][1], out)
    if args.leak:
        leak_table(Path(args.leak), out)
    unseen(runs, out)


if __name__ == "__main__":
    main()
