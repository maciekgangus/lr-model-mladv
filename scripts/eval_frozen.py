"""Score a metric run on the frozen evaluation set (``scripts/build_eval_set.py``).

Evaluates three cleanly separated regimes on identical pixels (clean / train_aug / unseen):

1. **Closed-set (seen languages only, learned prototypes):**
   ``unseen_archive`` (holdout sources never seen in training), ``modern``,
   ``known_source`` (test split of training sources), and ``all_seen``.
   Unseen-language few-shot prototypes do NOT compete here, avoiding the
   clean-real vs augmented/synthetic prototype mismatch (e.g. ``ru -> uk``).
2. **Unseen-language few-shot (N-way among held-out languages):**
   Averaged over ``--episodes`` draws of ``--shots`` clean support lines per
   held-out language (cross-source when a language has multiple sources).
3. **Generalised (all languages together, equal-footing few-shot prototypes):**
   All seen and unseen languages get ``--shots`` clean support prototypes from
   their own sources, averaged over ``--episodes`` draws.

    python scripts/eval_frozen.py --run experiments/v7A_line_cnn --eval data/eval_v2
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


def _episode_unseen(
    emb_clean: np.ndarray,
    emb_eval: np.ndarray,
    rows: list[dict],
    unseen: list[str],
    shots: int,
    episodes: int,
    seed: int = 0,
) -> tuple[float, float, dict[str, float]]:
    """N-way few-shot among held-out languages; cross-source support when possible."""
    rng = np.random.default_rng(seed)
    by_lang: dict[str, dict[str, list[int]]] = {lang: defaultdict(list) for lang in unseen}
    for i, r in enumerate(rows):
        if r["language"] in by_lang:
            by_lang[r["language"]][r["source"]].append(i)

    ep_accs: list[float] = []
    hit, cnt = defaultdict(int), defaultdict(int)
    for _ in range(episodes):
        sup_protos = []
        queries: list[tuple[int, list[int]]] = []
        for li, lang in enumerate(unseen):
            idx_by_src = by_lang[lang]
            eligible = [s for s, ix in idx_by_src.items() if len(ix) >= shots]
            if len(idx_by_src) > 1 and eligible:
                s = eligible[int(rng.integers(len(eligible)))]
                sup = list(rng.choice(idx_by_src[s], shots, replace=False))
                q = [i for t, ix in idx_by_src.items() if t != s for i in ix]
            else:
                pool = [i for ix in idx_by_src.values() for i in ix]
                perm = list(rng.permutation(pool))
                sup, q = perm[:shots], perm[shots:]
            p = emb_clean[sup].mean(0)
            sup_protos.append(p / max(np.linalg.norm(p), 1e-9))
            queries.append((li, q))
        P = np.stack(sup_protos)
        per_lang = []
        for li, q in queries:
            if not q:
                continue
            pred = (emb_eval[q] @ P.T).argmax(1)
            ok = int((pred == li).sum())
            hit[unseen[li]] += ok
            cnt[unseen[li]] += len(q)
            per_lang.append(ok / len(q))
        if per_lang:
            ep_accs.append(float(np.mean(per_lang)))
    per = {lang: round(hit[lang] / max(cnt[lang], 1), 4) for lang in unseen}
    return round(float(np.mean(ep_accs)), 4), round(float(np.std(ep_accs)), 4), per


def _episode_generalised_allshots(
    emb_clean: np.ndarray,
    emb_eval: np.ndarray,
    rows: list[dict],
    seen: list[str],
    unseen: list[str],
    shots: int,
    episodes: int,
    seed: int = 0,
) -> dict[str, float]:
    """24-way generalised eval where every language gets ``shots`` clean prototypes."""
    rng = np.random.default_rng(seed)
    labels = seen + unseen
    by_lang: dict[str, dict[str, list[int]]] = {lang: defaultdict(list) for lang in labels}
    for i, r in enumerate(rows):
        if r["language"] in by_lang and (r["language"] in unseen or r["part"] == "known_source"):
            by_lang[r["language"]][r["source"]].append(i)

    s_accs, u_accs, a_accs = [], [], []
    for _ in range(episodes):
        support: set[int] = set()
        protos = []
        for lang in labels:
            src_lists = {s: list(ix) for s, ix in by_lang[lang].items()}
            picks: list[int] = []
            while len(picks) < shots and any(src_lists.values()):
                for ix in src_lists.values():
                    if ix and len(picks) < shots:
                        picks.append(ix.pop(int(rng.integers(len(ix)))))
            support.update(picks)
            p = emb_clean[picks].mean(0)
            protos.append(p / max(np.linalg.norm(p), 1e-9))
        P = np.stack(protos)
        q = [i for i in range(len(rows)) if i not in support]
        qrows = [rows[i] for i in q]
        pred = np.array(labels)[(emb_eval[q] @ P.T).argmax(1)]
        s_m, _ = macro(qrows, pred, lambda r: r["part"] != "unseen_lang")
        u_m, _ = macro(qrows, pred, lambda r: r["part"] == "unseen_lang")
        a_m, _ = macro(qrows, pred, lambda r: True)
        s_accs.append(s_m)
        u_accs.append(u_m)
        a_accs.append(a_m)
    s, u, a = float(np.mean(s_accs)), float(np.mean(u_accs)), float(np.mean(a_accs))
    return {
        "seen": round(s, 4),
        "unseen": round(u, 4),
        "harmonic": round(2 * s * u / max(s + u, 1e-9), 4),
        "all": round(a, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--eval", default="data/eval_v2")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()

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
    unseen = sorted({r["language"] for r in rows} - set(seen))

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

    seen_idx = [i for i, r in enumerate(rows) if r["part"] != "unseen_lang"]
    seen_rows = [rows[i] for i in seen_idx]

    report: dict = {
        "run": str(run),
        "eval": str(ev),
        "n_total": len(rows),
        "n_seen": len(seen_rows),
        "seen": seen,
        "unseen": unseen,
        "shots": a.shots,
        "episodes": a.episodes,
        "versions": {},
    }
    lines = [
        f"# Frozen evaluation: {run.name}",
        "",
        f"- eval set: `{ev}` ({len(rows)} lines: {len(seen_rows)} seen-language, {len(rows) - len(seen_rows)} held-out)",
        f"- closed-set columns use **learned prototypes of the {len(seen)} seen languages only**",
        f"- few-shot columns average over {a.episodes} episodes ({a.shots} clean support lines/lang)",
        "",
        "| version | unseen_archive (seen) | modern (seen) | known_source (seen) | all_seen | unseen 3-way (xsrc) | gen. all-shots (seen / unseen / H) |",
        "|---|---|---|---|---|---|---|",
    ]

    for v in VERSIONS:
        pred_seen = np.array(seen)[(emb[v][seen_idx] @ protos.T).argmax(1)]
        res: dict = {}
        for name, keep in {
            "unseen_archive": lambda r: r["part"] == "unseen_archive",
            "modern": lambda r: r["era"] == "modern",
            "known_source": lambda r: r["part"] == "known_source",
            "all_seen": lambda r: True,
        }.items():
            m, per = macro(seen_rows, pred_seen, keep)
            res[name] = {
                "macro": round(m, 4),
                "per_language": {k: round(x, 4) for k, x in per.items()},
            }

        top = defaultdict(lambda: defaultdict(int))
        for r, p in zip(seen_rows, pred_seen):
            if p != r["language"]:
                top[r["language"]][p] += 1
        res["top_confusion"] = {k: max(d, key=d.get) for k, d in top.items()}

        src = defaultdict(lambda: [0, 0])
        for r, p in zip(seen_rows, pred_seen):
            s = src[(r["part"], r["source"], r["language"])]
            s[0] += int(p == r["language"])
            s[1] += 1
        res["per_source"] = {
            f"{k[0]}/{k[1]}/{k[2]}": round(c / n, 4) for k, (c, n) in sorted(src.items())
        }

        u_acc, u_std, u_per = _episode_unseen(
            emb["clean"], emb[v], rows, unseen, a.shots, a.episodes, seed=0
        )
        res["unseen_few_shot"] = {"acc": u_acc, "std": u_std, "per_language": u_per}
        res["generalised_allshots"] = _episode_generalised_allshots(
            emb["clean"], emb[v], rows, seen, unseen, a.shots, max(a.episodes // 2, 10), seed=0
        )
        report["versions"][v] = res

        g = res["generalised_allshots"]
        lines.append(
            f"| {v} | {res['unseen_archive']['macro']:.3f} | {res['modern']['macro']:.3f} | "
            f"{res['known_source']['macro']:.3f} | {res['all_seen']['macro']:.3f} | "
            f"{u_acc:.3f} ± {u_std:.3f} | {g['seen']:.3f} / {g['unseen']:.3f} / {g['harmonic']:.3f} |"
        )

        # Confusion matrix for closed-set seen languages
        n = len(seen)
        cm = np.zeros((n, n))
        for r, p in zip(seen_rows, pred_seen):
            cm[seen.index(r["language"]), seen.index(p)] += 1
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 8.5))
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(n), seen, rotation=90)
            ax.set_yticks(range(n), seen)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"{run.name}, {v} (closed-set, row-normalised)")
            fig.tight_layout()
            fig.savefig(run / f"confusion_frozen_{v}.png", dpi=100)
            plt.close(fig)
        except ImportError:
            pass

    clean, bad = report["versions"]["clean"], report["versions"]["unseen"]
    lines += [
        "",
        "## Per language (clean / unseen aug)",
        "",
        "| language | unseen_archive | modern | unseen 3-way |",
        "|---|---|---|---|",
    ]
    for lang in seen + unseen:
        cells = []
        for part in ("unseen_archive", "modern"):
            c, u = clean[part]["per_language"].get(lang), bad[part]["per_language"].get(lang)
            cells.append("-" if c is None else f"{c:.2f} / {u:.2f}")
        c3 = clean["unseen_few_shot"]["per_language"].get(lang)
        u3 = bad["unseen_few_shot"]["per_language"].get(lang)
        cells.append("-" if c3 is None else f"{c3:.2f} / {u3:.2f}")
        lines.append(f"| {lang} | " + " | ".join(cells) + " |")

    lines += ["", "## Most frequent wrong answer per seen language (clean)", ""]
    lines += [f"- {k} -> {x}" for k, x in sorted(clean["top_confusion"].items())]
    lines += ["", "## Per source (clean, closed-set)", "", "| part/source/language | acc |", "|---|---|"]
    lines += [f"| {k} | {x:.3f} |" for k, x in clean["per_source"].items()]

    (run / "eval_frozen.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (run / "eval_frozen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
