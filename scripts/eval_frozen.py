"""Score a metric run on the frozen evaluation set (``scripts/build_eval_set.py``).

Every line is classified among the run's learned language prototypes plus a
few-shot prototype for each language the run never saw: the mean embedding of
``--shots`` clean lines of that language (taken from several sources when it
has them; those lines are left out of the queries). Writes
``<run>/eval_frozen.json``, ``<run>/eval_frozen.md`` and one confusion matrix
per version.

With ``--all-shots`` the seen languages get few-shot prototypes too (``--shots``
clean lines from their known sources), so that every language competes on the
same footing; this matters for runs whose learned prototypes sit away from real
lines, such as those trained partly on synthetic lines. Outputs then end in
``_shots``.

Headline numbers, per version (clean / train_aug / unseen):
* ``unseen_archive``: mean over languages of the accuracy on sources the run
  never trained on;
* ``modern``: the same on modern lines of the seen languages (test + holdout);
* ``unseen_lang``: the same on the left-out languages (few-shot).

    python scripts/eval_frozen.py --run experiments/v6A_line_cnn --eval data/eval_v1
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

VERSIONS = ("clean", "train_aug", "unseen")


def macro(rows: list[dict], pred: np.ndarray, keep) -> tuple[float, dict[str, float]]:
    hit, cnt = defaultdict(int), defaultdict(int)
    for r, p in zip(rows, pred):
        if keep(r):
            cnt[r["language"]] += 1
            hit[r["language"]] += int(p == r["language"])
    per = {lang: hit[lang] / cnt[lang] for lang in sorted(cnt)}
    return (float(np.mean(list(per.values()))) if per else float("nan")), per


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--eval", default="data/eval_v1")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--all-shots", action="store_true")
    a = ap.parse_args()
    tag = "_shots" if a.all_shots else ""

    import torch

    from lr_model.models.build import build_model

    run = Path(a.run)
    payload = torch.load(run / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    cfg = payload["config"]
    seen = [k for k, _ in sorted(payload["langs"].items(), key=lambda kv: kv[1])]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model({**cfg["model"], "num_classes": len(seen), "pretrained": False}).to(device)
    model.load_state_dict(payload["model"])
    model.eval()

    ev = Path(a.eval)
    rows = [json.loads(x) for x in (ev / "index.jsonl").open(encoding="utf-8")]

    def embed(version: str) -> np.ndarray:
        out = []
        for i in range(0, len(rows), a.batch_size):
            batch = [
                cv2.imread(str(ev / version / r["file"]))[..., ::-1]
                for r in rows[i : i + a.batch_size]
            ]
            x = torch.from_numpy(np.stack(batch).transpose(0, 3, 1, 2).copy()).to(device).float()
            with torch.no_grad():
                z = model.net.embed((x - model.mean) / model.std)
            out.append(torch.nn.functional.normalize(z.float(), dim=1).cpu().numpy())
        return np.concatenate(out)

    emb = {v: embed(v) for v in VERSIONS}
    protos = (
        torch.nn.functional.normalize(model.net.prototypes.detach().float(), dim=1).cpu().numpy()
    )

    # few-shot prototypes of the left-out languages from clean lines
    rng = np.random.default_rng(0)
    unseen = sorted({r["language"] for r in rows} - set(seen))
    support: set[int] = set()

    def shot_proto(lang: str, pool) -> np.ndarray:
        by_src = defaultdict(list)
        for i, r in enumerate(rows):
            if r["language"] == lang and pool(r):
                by_src[r["source"]].append(i)
        picks: list[int] = []
        while len(picks) < a.shots and any(by_src.values()):
            for ix in by_src.values():
                if ix and len(picks) < a.shots:
                    picks.append(ix.pop(int(rng.integers(len(ix)))))
        support.update(picks)
        p = emb["clean"][picks].mean(0)
        return p / np.linalg.norm(p)

    if a.all_shots:
        protos = np.array(
            [shot_proto(lang, lambda r: r["part"] == "known_source") for lang in seen]
        )
    extra = [shot_proto(lang, lambda r: True) for lang in unseen]
    labels = seen + unseen
    all_protos = np.concatenate([protos, np.array(extra)]) if extra else protos
    q = [i for i in range(len(rows)) if i not in support]
    qrows = [rows[i] for i in q]

    report: dict = {
        "run": str(run),
        "eval": str(ev),
        "n": len(qrows),
        "seen": seen,
        "unseen": unseen,
        "versions": {},
    }
    lines = [
        f"# Frozen evaluation: {run.name}",
        "",
        f"{len(qrows)} lines; few-shot ({a.shots} clean lines) for "
        + ("every language" if a.all_shots else ", ".join(unseen)),
        "",
    ]
    lines += [
        "| version | unseen_archive | modern | unseen_lang | known_source | all | unseen_archive, seen only | modern, seen only |",
        "|---|---|---|---|---|---|---|---|",
    ]
    tables = []
    for v in VERSIONS:
        pred = np.array(labels)[(emb[v][q] @ all_protos.T).argmax(1)]
        # seen languages classified among the learned prototypes only, without
        # the few-shot prototypes of the left-out languages competing
        pred_seen = np.array(seen)[(emb[v][q] @ protos.T).argmax(1)]
        res = {}
        for name, keep in {
            "unseen_archive_seen_only": lambda r: r["part"] == "unseen_archive",
            "modern_seen_only": lambda r: r["part"] != "unseen_lang" and r["era"] == "modern",
        }.items():
            m, per = macro(qrows, pred_seen, keep)
            res[name] = {
                "macro": round(m, 4),
                "per_language": {k: round(x, 4) for k, x in per.items()},
            }
        top = defaultdict(lambda: defaultdict(int))
        for r, p in zip(qrows, pred):
            if p != r["language"]:
                top[r["language"]][p] += 1
        res["top_confusion"] = {k: max(d, key=d.get) for k, d in top.items()}
        for name, keep in {
            "unseen_archive": lambda r: r["part"] == "unseen_archive",
            "modern": lambda r: r["part"] != "unseen_lang" and r["era"] == "modern",
            "unseen_lang": lambda r: r["part"] == "unseen_lang",
            "known_source": lambda r: r["part"] == "known_source",
            "all": lambda r: True,
        }.items():
            m, per = macro(qrows, pred, keep)
            res[name] = {
                "macro": round(m, 4),
                "per_language": {k: round(x, 4) for k, x in per.items()},
            }
        src = defaultdict(lambda: [0, 0])
        for r, p in zip(qrows, pred):
            s = src[(r["part"], r["source"], r["language"])]
            s[0] += int(p == r["language"])
            s[1] += 1
        res["per_source"] = {
            f"{k[0]}/{k[1]}/{k[2]}": round(c / n, 4) for k, (c, n) in sorted(src.items())
        }
        report["versions"][v] = res
        lines.append(
            f"| {v} | "
            + " | ".join(
                f"{res[k]['macro']:.3f}"
                for k in (
                    "unseen_archive",
                    "modern",
                    "unseen_lang",
                    "known_source",
                    "all",
                    "unseen_archive_seen_only",
                    "modern_seen_only",
                )
            )
            + " |"
        )
        tables.append(res)
        n = len(labels)
        cm = np.zeros((n, n))
        for r, p in zip(qrows, pred):
            cm[labels.index(r["language"]), labels.index(p)] += 1
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(11, 9))
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(n), labels, rotation=90)
            ax.set_yticks(range(n), labels)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"{run.name}, {v} (row-normalised)")
            fig.tight_layout()
            fig.savefig(run / f"confusion_frozen{tag}_{v}.png", dpi=100)
            plt.close(fig)
        except ImportError:
            pass
    lines += [
        "",
        "## Per language (macro parts, clean / unseen)",
        "",
        "| language | unseen_archive | modern | unseen_lang |",
        "|---|---|---|---|",
    ]
    clean, bad = report["versions"]["clean"], report["versions"]["unseen"]
    for lang in labels:
        cells = []
        for part in ("unseen_archive", "modern", "unseen_lang"):
            c, u = clean[part]["per_language"].get(lang), bad[part]["per_language"].get(lang)
            cells.append("-" if c is None else f"{c:.2f} / {u:.2f}")
        lines.append(f"| {lang} | " + " | ".join(cells) + " |")
    lines += ["", "## Most frequent wrong answer per language (clean)", ""]
    lines += [f"- {k} -> {x}" for k, x in sorted(clean["top_confusion"].items())]
    lines += ["", "## Per source (clean)", "", "| part/source/language | acc |", "|---|---|"]
    lines += [f"| {k} | {x:.3f} |" for k, x in clean["per_source"].items()]
    (run / f"eval_frozen{tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (run / f"eval_frozen{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:10]))


if __name__ == "__main__":
    main()
