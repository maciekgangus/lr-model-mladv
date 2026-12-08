"""Probe a metric model on languages it never saw (config ``data.exclude_languages``).

Embeds held-out-language rows from every split (none of them reached training)
and seen-language rows from test + holdout, then reports:

* few-shot N-way accuracy among the held-out languages: k support images per
  language are averaged into a prototype and the nearest prototype wins. With
  ``xsrc`` the support and the queries come from different sources whenever the
  language has more than one, so matching the scanner or paper does not count;
* generalised accuracy: the learned prototypes of the seen languages plus the
  few-shot prototypes of the held-out ones, every query classified among all;
* k-means NMI against language and against source: when the source NMI is the
  higher one, the embedding groups images by dataset, not by language;
* a t-SNE plot of the embeddings.

    .venv/bin/python -m lr_model.eval.unseen --run experiments/metric_cnn_heldout
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from lr_model.eval.evaluate import find_run_dir
from lr_model.train.train import TrainConfig, resolve_dir

SHOTS = (1, 5, 20)
QUERIES_PER_LANG = 100


def sample_rows(splits_dir, split_names, keep, cap: int, rng) -> list[dict]:
    """Rows of ``split_names`` whose language passes ``keep``, at most ``cap`` per source."""
    from lr_model.data.dataset import load_split

    by_src: dict[str, list[dict]] = defaultdict(list)
    for name in split_names:
        for r in load_split(splits_dir / f"{name}.jsonl"):
            # originals only: no augmented copies, no synthetic lines
            if (
                keep(r["language"])
                and r["source"] != "synth"
                and not r["source"].startswith("augmented")
            ):
                by_src[r["source"]].append(r)
    out = []
    for rows in by_src.values():
        rng.shuffle(rows)
        out += rows[:cap]
    return out


def embed(model, rows, cfg, device, torch, batch_size: int, workers: int) -> np.ndarray:
    from torch.utils.data import DataLoader

    from lr_model.data.build_manifest import TARGET_LANGS
    from lr_model.data.cache import cache_dir_for
    from lr_model.data.dataset import ManifestDataset

    size = cfg.data.get("image_size", 384)
    page_mode = cfg.data.get("page_mode", "full")
    cache = cache_dir_for(size, page_mode) if cfg.data.get("use_cache", True) else None
    root = resolve_dir(cfg.data.get("root", "data/processed"))
    ds = ManifestDataset(
        rows,
        root=root,
        image_size=size,
        langs=TARGET_LANGS,
        cache_dir=cache,
        page_mode=page_mode,
        line_size=cfg.data.get("line_size"),
    )
    assert len(ds.rows) == len(rows), "every probed row must keep its place"
    dl = DataLoader(ds, batch_size=batch_size, num_workers=workers)
    out = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for x, _ in dl:
            x = x.to(device).float()
            out.append(model.net.embed((x - model.mean) / model.std).float().cpu())
    return torch.cat(out).numpy()


def split_support(idx_by_src: dict[str, list[int]], k: int, xsrc: bool, rng):
    """(support, queries) index lists for one language."""
    srcs = [s for s, ix in idx_by_src.items() if len(ix) > k]
    if xsrc and len(idx_by_src) > 1 and srcs:
        s = srcs[rng.integers(len(srcs))]
        sup = list(rng.choice(idx_by_src[s], k, replace=False))
        rest = [i for t, ix in idx_by_src.items() if t != s for i in ix]
    else:
        pool = [i for ix in idx_by_src.values() for i in ix]
        perm = list(rng.permutation(pool))
        sup, rest = perm[:k], perm[k:]
    q = list(rng.choice(rest, min(QUERIES_PER_LANG, len(rest)), replace=False))
    return sup, q


def protos_of(emb, support):
    p = np.stack([emb[s].mean(0) for s in support])
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def few_shot(emb, rows, langs: list[str], k: int, xsrc: bool, episodes: int, rng) -> dict:
    """Mean/std N-way accuracy over ``episodes`` and per-language recall."""
    idx: dict[str, dict[str, list[int]]] = {lang: defaultdict(list) for lang in langs}
    for i, r in enumerate(rows):
        if r["language"] in idx:
            idx[r["language"]][r["source"]].append(i)
    accs, hit, cnt = [], defaultdict(int), defaultdict(int)
    for _ in range(episodes):
        sq = [split_support(idx[lang], k, xsrc, rng) for lang in langs]
        protos = protos_of(emb, [s for s, _ in sq])
        ok = n = 0
        for li, (_, q) in enumerate(sq):
            pred = (emb[q] @ protos.T).argmax(1)
            hit[langs[li]] += int((pred == li).sum())
            cnt[langs[li]] += len(q)
            ok, n = ok + int((pred == li).sum()), n + len(q)
        accs.append(ok / max(n, 1))
    return {
        "acc": round(float(np.mean(accs)), 4),
        "std": round(float(np.std(accs)), 4),
        "per_language_recall": {lang: round(hit[lang] / max(cnt[lang], 1), 4) for lang in langs},
    }


def generalised(
    emb, rows, seen_protos, seen: list[str], unseen: list[str], k: int, episodes: int, rng
):
    """Seen + held-out languages classified together (learned + few-shot prototypes)."""
    idx: dict[str, dict[str, list[int]]] = {lang: defaultdict(list) for lang in unseen}
    for i, r in enumerate(rows):
        if r["language"] in idx:
            idx[r["language"]][r["source"]].append(i)
    seen_q = [i for i, r in enumerate(rows) if r["language"] in seen]
    seen_y = np.array([seen.index(rows[i]["language"]) for i in seen_q])
    a_seen, a_unseen = [], []
    for _ in range(episodes):
        sq = [split_support(idx[lang], k, True, rng) for lang in unseen]
        protos = np.concatenate([seen_protos, protos_of(emb, [s for s, _ in sq])])
        a_seen.append(float(((emb[seen_q] @ protos.T).argmax(1) == seen_y).mean()))
        ok = sum(
            int(((emb[q] @ protos.T).argmax(1) == len(seen) + li).sum())
            for li, (_, q) in enumerate(sq)
        )
        a_unseen.append(ok / max(sum(len(q) for _, q in sq), 1))
    s, u = float(np.mean(a_seen)), float(np.mean(a_unseen))
    return {
        "seen_acc": round(s, 4),
        "unseen_acc": round(u, 4),
        "harmonic": round(2 * s * u / max(s + u, 1e-9), 4),
    }


def nmi(emb, labels, n_clusters: int, seed: int) -> float:
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score

    pred = KMeans(n_clusters, n_init=10, random_state=seed).fit_predict(emb)
    return round(float(normalized_mutual_info_score(labels, pred)), 4)


def plot_tsne(emb, rows, unseen: set[str], path, seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(rows))[:4000]
    xy = TSNE(init="pca", random_state=seed).fit_transform(emb[pick])
    langs = sorted({rows[i]["language"] for i in pick})
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(12, 10))
    for j, lang in enumerate(langs):
        m = np.array([rows[i]["language"] == lang for i in pick])
        held = lang in unseen
        ax.scatter(
            xy[m, 0],
            xy[m, 1],
            s=14 if held else 4,
            color=cmap(j % 20),
            marker="x" if held else "o",
            label=f"{lang}{' (held out)' if held else ''}",
        )
    ax.legend(markerscale=3, fontsize=8, ncol=2)
    ax.set_title("t-SNE of embeddings; x = held-out languages")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def render(m: dict) -> str:
    unseen = m["unseen_languages"]
    lines = [
        "# Unseen-language report",
        "",
        f"- held-out languages: {', '.join(unseen)} "
        f"(chance in {len(unseen)}-way = {1 / len(unseen):.3f})",
        f"- probed rows: {m['n_rows']} ({m['n_unseen_rows']} held-out)",
        "",
        "## Few-shot among held-out languages",
        "",
        "| shots | acc (any support) | acc (support from another source) |",
        "|---|---|---|",
    ]
    for k in SHOTS:
        a, x = m["few_shot"][f"k{k}"], m["few_shot"][f"k{k}_xsrc"]
        lines.append(f"| {k} | {a['acc']} ± {a['std']} | {x['acc']} ± {x['std']} |")
    g = m["generalised_k5"]
    lines += [
        "",
        "## Generalised (seen + held-out together, 5-shot)",
        "",
        f"- seen acc {g['seen_acc']}, held-out acc {g['unseen_acc']}, "
        f"harmonic mean **{g['harmonic']}**",
        "",
        "## Clustering (k-means, NMI)",
        "",
        "| embeddings | NMI vs language | NMI vs source |",
        "|---|---|---|",
        f"| held-out only | {m['nmi']['unseen_lang']} | {m['nmi']['unseen_source']} |",
        f"| all | {m['nmi']['all_lang']} | {m['nmi']['all_source']} |",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=None, help="experiments/<run_name> (default: newest)")
    ap.add_argument("--cap-per-source", type=int, default=400)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F

    from lr_model.models.build import build_model

    run_dir = find_run_dir(args.run)
    payload = torch.load(
        run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False
    )
    cfg = TrainConfig(
        **{k: v for k, v in payload["config"].items() if k in TrainConfig.__dataclass_fields__}
    )
    unseen = sorted(cfg.data.get("exclude_languages", []))
    if len(unseen) < 2:
        raise SystemExit("config has fewer than 2 data.exclude_languages - nothing to probe")
    langs = payload["langs"]
    seen = [k for k, _ in sorted(langs.items(), key=lambda kv: kv[1])]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model({**cfg.model, "pretrained": False}).to(device)
    model.load_state_dict(payload["model"])

    rng = np.random.default_rng(cfg.seed)
    splits_dir = resolve_dir(cfg.data["splits_dir"])
    excl = set(cfg.data.get("exclude_sources", []))
    rows = sample_rows(
        splits_dir,
        ("train", "val", "test", "holdout"),
        lambda lang: lang in unseen,
        args.cap_per_source,
        rng,
    )
    rows += sample_rows(
        splits_dir, ("test", "holdout"), lambda lang: lang in langs, args.cap_per_source // 2, rng
    )
    rows = [r for r in rows if r["source"] not in excl]
    unseen = [lang for lang in unseen if any(r["language"] == lang for r in rows)]
    print(f"probing {len(rows)} rows, held-out languages {unseen}", flush=True)
    emb = embed(model, rows, cfg, device, torch, args.batch_size, args.workers)

    seen_protos = F.normalize(model.net.prototypes.detach().float().cpu(), dim=1).numpy()
    is_unseen = np.array([r["language"] in unseen for r in rows])
    m = {
        "unseen_languages": unseen,
        "n_rows": len(rows),
        "n_unseen_rows": int(is_unseen.sum()),
        "few_shot": {},
        "generalised_k5": generalised(
            emb, rows, seen_protos, seen, unseen, 5, args.episodes // 4, rng
        ),
        "nmi": {
            "unseen_lang": nmi(
                emb[is_unseen],
                [r["language"] for r in rows if r["language"] in unseen],
                len(unseen),
                cfg.seed,
            ),
            "unseen_source": nmi(
                emb[is_unseen],
                [r["source"] for r in rows if r["language"] in unseen],
                len(unseen),
                cfg.seed,
            ),
            "all_lang": nmi(
                emb, [r["language"] for r in rows], len({r["language"] for r in rows}), cfg.seed
            ),
            "all_source": nmi(
                emb, [r["source"] for r in rows], len({r["language"] for r in rows}), cfg.seed
            ),
        },
    }
    for k in SHOTS:
        m["few_shot"][f"k{k}"] = few_shot(emb, rows, unseen, k, False, args.episodes, rng)
        m["few_shot"][f"k{k}_xsrc"] = few_shot(emb, rows, unseen, k, True, args.episodes, rng)
    (run_dir / "eval_unseen.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (run_dir / "eval_unseen.md").write_text(render(m), encoding="utf-8")
    try:
        plot_tsne(emb, rows, set(unseen), run_dir / "tsne_unseen.png", cfg.seed)
    except ImportError:
        pass
    print(render(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
