"""Metric-learning pilot: which methods could help, tested on a trained model's embeddings.

Reads the dump of :mod:`lr_model.eval.pilot_embed` and runs cheap tests; none of
them retrains the backbone. Each test stands in for one training-time method:

* T1 - several prototypes per language (k-means): Sub-center ArcFace;
* T2 - mean prototypes instead of learned ones: Prototypical Networks;
* T3 - source directions projected out (INLP): the source adversary (``adv_weight``);
* T4 - one prototype added from k labelled lines: a prototype bank, no training;
* T5 - new heads on the frozen backbone features: choice of loss, hard negatives;
* T6 - prototypes from synthetic lines only: missing languages via synthetic data;
* T7 - T4 grown with the source's unlabelled lines: a semi-supervised bank (BD-CSPN);
* T8 - where errors go, hubness fixes (CL2N, CSLS): sink prototypes;
* T9 - a bank in a whitened space, bias from a budget: LDA / WCCN metric, calibrated bank.

Queries are the test split (seen sources) and the *pilot* half of the holdout.
The *final* half is not read unless ``--final`` is given: choose methods on the
pilot half, report the chosen ones on the final half once.

The backbone stays the one the checkpoint learned, so a test shows whether a
method has room to help, not how much full training with it would give.

    .venv/bin/python -m lr_model.eval.pilot --dump experiments/v3_line_cnn/pilot
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from lr_model.eval.unseen import protos_of, split_support

SHOTS = (1, 5, 10, 20)
GEN_SHOTS = (1, 5, 20)
SEMI_SHOTS = (1, 5)
GROWS = (0.0, 0.2, 0.5)  # T7: share of the unlabelled pool the prototype takes in
GATE_SHOTS = (1, 5, 10)
BUDGETS = (0.002, 0.005)  # T9: share of real train lines one added prototype may claim


# --------------------------------------------------------------------------- data


class Dump:
    """Arrays and rows of one ``pilot_embed`` dump."""

    def __init__(self, path: str | Path):
        path = Path(path)
        a = np.load(path / "arrays.npz")
        self.feats, self.emb, self.protos = a["feats"], a["emb"], a["protos"]
        self.seen = [str(s) for s in a["seen"]]
        self.unseen = [str(s) for s in a["unseen"]]
        with (path / "rows.jsonl").open(encoding="utf-8") as fh:
            self.rows = [json.loads(line) for line in fh if line.strip()]
        assert len(self.rows) == len(self.emb)
        # the checkpoint has a prototype for every target language, also for the
        # ones with no training data at all; those never saw a line, so drop them
        present = {r["language"] for r in self.rows if r["role"] == "train"}
        keep = [i for i, lang in enumerate(self.seen) if lang in present]
        self.untrained = [lang for lang in self.seen if lang not in present]
        self.seen = [self.seen[i] for i in keep]
        self.protos = self.protos[keep]
        self.lang_id = {lang: i for i, lang in enumerate(self.seen)}

    def idx(self, roles, real_only: bool = False, langs=None) -> np.ndarray:
        roles = {roles} if isinstance(roles, str) else set(roles)
        return np.array(
            [
                i
                for i, r in enumerate(self.rows)
                if r["role"] in roles
                and (not real_only or r["source"] != "synth")
                and (langs is None or r["language"] in langs)
            ],
            dtype=int,
        )

    def y(self, idx) -> np.ndarray:
        return np.array([self.lang_id[self.rows[i]["language"]] for i in idx])


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ----------------------------------------------------------------- classification


def classify(emb: np.ndarray, bank: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Label of the most similar prototype; a label may own several prototypes."""
    sim = emb @ bank.T
    best = np.full((len(emb), int(lab.max()) + 1), -np.inf)
    for label in np.unique(lab):
        best[:, label] = sim[:, lab == label].max(1)
    return best.argmax(1)


def balanced(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean recall over the labels present in ``y``."""
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def per_group(rows, idx, y, pred) -> dict[str, float]:
    """Recall per ``source/language`` of the rows ``idx``."""
    hit, cnt = defaultdict(int), defaultdict(int)
    for i, t, p in zip(idx, y, pred):
        g = f"{rows[i]['source']}/{rows[i]['language']}"
        hit[g] += int(t == p)
        cnt[g] += 1
    return {g: round(hit[g] / cnt[g], 3) for g in sorted(cnt)}


def score_bank(d: Dump, emb, bank, lab, eval_role: str) -> dict:
    """Balanced accuracy on test and on the holdout half, recall per holdout source."""
    out = {}
    for role in ("test", eval_role):
        ix = d.idx(role, real_only=True)
        y, pred = d.y(ix), classify(emb[ix], bank, lab)
        out[role] = round(balanced(y, pred), 4)
        if role == eval_role:
            out["groups"] = per_group(d.rows, ix, y, pred)
    return out


# --------------------------------------------------------------------- prototypes


def learned_bank(d: Dump):
    return d.protos, np.arange(len(d.seen))


def mean_bank(d: Dump, emb, idx=None):
    """One prototype per seen language: mean of its train embeddings."""
    idx = d.idx("train") if idx is None else idx
    y = d.y(idx)
    return l2n(np.stack([emb[idx[y == c]].mean(0) for c in range(len(d.seen))])), np.arange(
        len(d.seen)
    )


def kmeans_bank(d: Dump, emb, k: int, seed: int = 0):
    """Up to ``k`` prototypes per seen language: k-means centres of its train embeddings."""
    from sklearn.cluster import KMeans

    idx = d.idx("train")
    y = d.y(idx)
    bank, lab = [], []
    for c in range(len(d.seen)):
        e = emb[idx[y == c]]
        n = min(k, len(e))
        centres = e.mean(0, keepdims=True) if n == 1 else KMeans(n, n_init=4, random_state=seed).fit(e).cluster_centers_
        bank.append(l2n(centres))
        lab += [c] * n
    return np.concatenate(bank), np.array(lab)


# ------------------------------------------------------------------- generalised


def generalised(d: Dump, emb, bank, lab, eval_role: str, k: int, episodes: int, rng) -> dict:
    """Seen and held-out languages classified together (as ``unseen.generalised``).

    Any prototype bank for the seen languages, k-shot prototypes for the new ones.
    """
    by: dict[str, dict[str, list[int]]] = {lang: defaultdict(list) for lang in d.unseen}
    for i in d.idx("unseen", real_only=True):
        by[d.rows[i]["language"]][d.rows[i]["source"]].append(int(i))
    langs = [lang for lang in d.unseen if sum(map(len, by[lang].values())) > k + 5]
    if not langs:
        return {}
    q_seen = d.idx(("test", eval_role), real_only=True)
    y_seen = d.y(q_seen)
    a_seen, a_new = [], []
    for _ in range(episodes):
        sq = [split_support(by[lang], k, True, rng) for lang in langs]
        new = protos_of(emb, [s for s, _ in sq])
        b = np.concatenate([bank, new])
        lb = np.concatenate([lab, len(d.seen) + np.arange(len(langs))])
        a_seen.append(float((classify(emb[q_seen], b, lb) == y_seen).mean()))
        ok = sum(int((classify(emb[q], b, lb) == len(d.seen) + j).sum()) for j, (_, q) in enumerate(sq))
        a_new.append(ok / max(sum(len(q) for _, q in sq), 1))
    s, u = float(np.mean(a_seen)), float(np.mean(a_new))
    return {"seen": round(s, 4), "new": round(u, 4), "harmonic": round(2 * s * u / max(s + u, 1e-9), 4)}


# ----------------------------------------------------------- T3: source removal


def source_probe(emb, rows, idx, seed: int = 0) -> tuple[float, float]:
    """Accuracy of guessing the source *within* each multi-source language, and its baseline.

    Cross-validated logistic regression on the embedding; the baseline is the
    majority class.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    accs, bases = [], []
    by = defaultdict(list)
    for i in idx:
        by[rows[i]["language"]].append(i)
    for ix in by.values():
        src = np.array([rows[i]["source"] for i in ix])
        names, counts = np.unique(src, return_counts=True)
        if len(names) < 2 or counts.min() < 5:
            continue
        clf = LogisticRegression(max_iter=2000, random_state=seed)
        accs.append(cross_val_score(clf, emb[ix], src, cv=3).mean())
        bases.append(counts.max() / counts.sum())
    return (round(float(np.mean(accs)), 4), round(float(np.mean(bases)), 4)) if accs else (0.0, 0.0)


def inlp(emb, rows, idx, iters: int = 3, seed: int = 0) -> np.ndarray:
    """Projection removing the directions that tell sources of one language apart.

    Iterative nullspace projection (INLP, Ravfogel et al. 2020) with a linear
    classifier of the source.
    """
    from sklearn.linear_model import LogisticRegression

    dim = emb.shape[1]
    P = np.eye(dim)
    keys = np.array([f"{rows[i]['language']}|{rows[i]['source']}" for i in idx])
    langs = np.array([rows[i]["language"] for i in idx])
    multi = [lang for lang in np.unique(langs) if len(np.unique(keys[langs == lang])) > 1]
    if not multi:
        return P
    m = np.isin(langs, multi)
    for _ in range(iters):
        ws = []
        x = emb[idx[m]] @ P
        for lang in multi:
            sel = langs[m] == lang
            clf = LogisticRegression(max_iter=2000, random_state=seed).fit(x[sel], keys[m][sel])
            ws.append(clf.coef_)
        w = np.concatenate(ws)
        _, s, vt = np.linalg.svd(w, full_matrices=False)
        basis = vt[s > 1e-8 * s.max()]
        P = P @ (np.eye(dim) - basis.T @ basis)
    return P


# -------------------------------------------------------- T4: adaptation curves


def adapt_curve(d: Dump, emb, bank, lab, target, label: int, shots, episodes: int, rng) -> dict:
    """Recall on ``target`` when a prototype from k of its lines joins the bank.

    The prototype gets label ``label``; queries never share a page with the support.
    Also the balanced accuracy on the seen test set with the extra prototype
    (does the new prototype steal lines from other languages?).
    """
    parents = np.array([str(d.rows[i].get("parent_id") or d.rows[i]["id"]) for i in target])
    test = d.idx("test", real_only=True)
    y_test = d.y(test)
    zero = classify(emb[target], bank, lab)
    out = {"n": int(len(target)), "k0": round(float((zero == label).mean()), 3)}
    for k in shots:
        if len(np.unique(parents)) < 2 or len(target) < k + 10:
            continue
        rec, side = [], []
        for _ in range(episodes):
            sup = rng.choice(len(target), k, replace=False)
            q = ~np.isin(parents, parents[sup])
            if not q.any():
                continue
            b = np.concatenate([bank, l2n(emb[target[sup]].mean(0, keepdims=True))])
            lb = np.append(lab, label)
            rec.append(float((classify(emb[target[q]], b, lb) == label).mean()))
            side.append(balanced(y_test, classify(emb[test], b, lb)))
        if rec:
            out[f"k{k}"] = round(float(np.mean(rec)), 3)
            out[f"k{k}_test"] = round(float(np.mean(side)), 4)
    return out


# ------------------------------------------------------ T5: heads on frozen features


class ScriptBatchSampler:
    """P x K batches like ``LangSourceBatchSampler``, sometimes from one script only.

    With probability ``p_hard`` the batch holds only languages of one script
    (hard negatives); K is raised to keep the batch size.
    """

    def __init__(self, rows, label_of, p_langs, k, steps, script_of, p_hard=0.5, seed=0):
        import random

        from lr_model.train.train_metric import LangSourceBatchSampler

        self.base = LangSourceBatchSampler(rows, label_of, p_langs, k, steps, seed)
        self.p, self.k, self.steps, self.p_hard = p_langs, k, steps, p_hard
        self.rng = random.Random(seed + 1)
        groups = defaultdict(list)
        for lang, i in label_of.items():
            if i in self.base.by:
                groups[script_of(lang)].append(i)
        self.groups = [sorted(g) for g in groups.values() if len(g) > 1]

    def __len__(self):
        return self.steps

    def __iter__(self):
        for batch in self.base:
            if not self.groups or self.rng.random() >= self.p_hard:
                yield batch, self.k
                continue
            langs = self.rng.choice(self.groups)
            k = max(2, round(self.p * self.k / len(langs)))
            out = []
            for lang in langs:
                srcs = list(self.base.by[lang].values())
                self.rng.shuffle(srcs)
                for j in range(k):
                    pool = srcs[j % len(srcs)]
                    out.append(pool[self.rng.randrange(len(pool))])
            yield out, k


def script_of(lang: str) -> str:
    from lr_model.data.build_manifest import LANG_SCRIPTS

    return sorted(LANG_SCRIPTS.get(lang, {lang}))[0]


HEADS = ("arcface_supcon", "arcface", "subcenter3_supcon", "protonet", "arcface_supcon_hard")


def train_head(d: Dump, variant: str, seed: int, steps: int, p: int, k: int):
    """A new projection head (and prototypes) on the frozen backbone features.

    Returns (embeddings of every row, prototype bank, bank labels).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from lr_model.models.metric import arcface_logits, cross_source_supcon
    from lr_model.train.train_metric import LangSourceBatchSampler

    torch.manual_seed(seed)
    tr = d.idx("train")
    rows = [d.rows[i] for i in tr]
    x_all = torch.from_numpy(d.feats).float()
    x = x_all[tr]
    y = torch.from_numpy(d.y(tr))
    src_ids = {s: j for j, s in enumerate(sorted({r["source"] for r in rows}))}
    src = torch.tensor([src_ids[r["source"]] for r in rows])
    n_cls, n_sub = len(d.seen), 3 if variant.startswith("subcenter3") else 1
    proj = nn.Sequential(nn.Linear(x.shape[1], 512), nn.GELU(), nn.Linear(512, 128))
    protos = nn.Parameter(torch.randn(n_cls * n_sub, 128) * 0.01)
    opt = torch.optim.AdamW(list(proj.parameters()) + [protos], lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    p = min(p, n_cls)
    if variant.endswith("_hard"):
        sampler = ScriptBatchSampler(rows, d.lang_id, p, k, steps, script_of, seed=seed)
    else:
        sampler = ((b, k) for b in LangSourceBatchSampler(rows, d.lang_id, p, k, steps, seed))
    scale, warm = 30.0, max(steps // 10, 1)
    for step, (batch, kb) in enumerate(sampler):
        b = torch.tensor(batch)
        z = F.normalize(proj(x[b]), dim=1)
        if variant == "protonet":
            zb = z.view(-1, kb, z.shape[1])
            ns = kb // 2
            sup = F.normalize(zb[:, :ns].mean(1), dim=1)
            q = zb[:, ns:].reshape(-1, z.shape[1])
            target = torch.arange(zb.shape[0]).repeat_interleave(kb - ns)
            loss = F.cross_entropy(scale * q @ sup.t(), target)
        else:
            cos = (z @ F.normalize(protos, dim=1).t()).view(len(b), n_cls, n_sub).max(-1).values
            m = 0.2 * min(1.0, step / warm)
            loss = F.cross_entropy(arcface_logits(cos, y[b], m, scale), y[b])
            if "supcon" in variant:
                loss = loss + 0.5 * cross_source_supcon(z, y[b], src[b], 0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        emb = F.normalize(proj(x_all), dim=1).numpy()
        if variant == "protonet":
            bank, lab = mean_bank(d, emb)
        else:
            bank = F.normalize(protos, dim=1).numpy()
            lab = np.repeat(np.arange(n_cls), n_sub)
    return emb, bank, lab


# -------------------------------------------------------------------- T6: synthetic


def synth_test(d: Dump, emb, bank, lab, eval_role: str, rng, n_synth=(20, 200)) -> dict:
    """Held-out languages added with prototypes from their synthetic lines only.

    Queried with their real lines; also how far synthetic sits from real per language.
    """
    out: dict = {"cos_synth_real": {}}
    tr = d.idx("train")
    for lang in d.seen:
        real = [i for i in tr if d.rows[i]["language"] == lang and d.rows[i]["source"] != "synth"]
        syn = [i for i in tr if d.rows[i]["language"] == lang and d.rows[i]["source"] == "synth"]
        if real and syn:
            out["cos_synth_real"][lang] = round(
                float(l2n(emb[real].mean(0)) @ l2n(emb[syn].mean(0))), 3
            )
    un = d.idx("unseen")
    syn = {lang: [i for i in un if d.rows[i]["language"] == lang and d.rows[i]["source"] == "synth"] for lang in d.unseen}
    real = {lang: [i for i in un if d.rows[i]["language"] == lang and d.rows[i]["source"] != "synth"] for lang in d.unseen}
    langs = [lang for lang in d.unseen if syn[lang] and real[lang]]
    if not langs:
        return out
    q_seen = d.idx(("test", eval_role), real_only=True)
    y_seen = d.y(q_seen)
    for n in n_synth:
        new = l2n(np.stack([emb[rng.permutation(syn[lang])[:n]].mean(0) for lang in langs]))
        b = np.concatenate([bank, new])
        lb = np.concatenate([lab, len(d.seen) + np.arange(len(langs))])
        rec = {
            lang: round(float((classify(emb[real[lang]], b, lb) == len(d.seen) + j).mean()), 3)
            for j, lang in enumerate(langs)
        }
        out[f"synth{n}"] = {
            "new_per_language": rec,
            "new": round(float(np.mean(list(rec.values()))), 4),
            "seen": round(float((classify(emb[q_seen], b, lb) == y_seen).mean()), 4),
        }
    return out


# ------------------------------------------------------- T7: semi-supervised bank


def _page_split(d: Dump, target, k: int, rng):
    """k support rows of ``target`` and the query rows that share no page with them."""
    parents = np.array([str(d.rows[i].get("parent_id") or d.rows[i]["id"]) for i in target])
    sup = rng.choice(len(target), k, replace=False)
    q = ~np.isin(parents, parents[sup])
    return target[sup], target[q]


def grow_prototype(emb_sup, pool, grow: float, iters: int = 3) -> np.ndarray:
    """Prototype of the labelled ``emb_sup``, grown with the nearest unlabelled lines.

    Pulled ``iters`` times towards the ``grow`` share of ``pool`` nearest to it
    (half support, half pool).
    """
    base = l2n(emb_sup.mean(0))
    proto = base
    if grow <= 0 or len(pool) == 0:
        return proto
    m = max(1, int(grow * len(pool)))
    for _ in range(iters):
        near = np.argsort(-(pool @ proto))[:m]
        proto = l2n(0.5 * base + 0.5 * l2n(pool[near].mean(0)))
    return proto


def semi_curve(d: Dump, emb, bank, lab, target, label: int, shots, grows, episodes: int, rng) -> dict:
    """Like :func:`adapt_curve`, but the prototype also takes in unlabelled target lines.

    The pool is the queries themselves (transductive, labels never read). Assumes
    it is one source in one language, as a newly added archive is.
    """
    test = d.idx("test", real_only=True)
    y_test = d.y(test)
    out: dict = {"n": int(len(target))}
    for k in shots:
        if len(target) < k + 10:
            continue
        rec: dict = defaultdict(list)
        side: dict = defaultdict(list)
        for _ in range(episodes):
            sup, query = _page_split(d, target, k, rng)
            if not len(query):
                continue
            lb = np.append(lab, label)
            for g in grows:
                b = np.concatenate([bank, grow_prototype(emb[sup], emb[query], g)[None]])
                rec[g].append(float((classify(emb[query], b, lb) == label).mean()))
                if label < len(d.seen):
                    side[g].append(balanced(y_test, classify(emb[test], b, lb)))
        for g in grows:
            if rec[g]:
                out[f"k{k}_g{g:g}"] = round(float(np.mean(rec[g])), 3)
                if side[g]:
                    out[f"k{k}_g{g:g}_test"] = round(float(np.mean(side[g])), 4)
    return out


# --------------------------------------------------------- T8: sink prototypes


def score_fn(d: Dump, emb, scores, eval_role: str) -> dict:
    """:func:`score_bank` for any ``scores(emb) -> (n, n_languages)`` function."""
    out = {}
    for role in ("test", eval_role):
        ix = d.idx(role, real_only=True)
        y, pred = d.y(ix), scores(emb[ix]).argmax(1)
        out[role] = round(balanced(y, pred), 4)
        if role == eval_role:
            out["groups"] = per_group(d.rows, ix, y, pred)
    return out


def sinks(d: Dump, emb, eval_role: str, csls_k: int = 10) -> dict:
    """Where the holdout lines go and which prototypes take other languages' lines.

    Also why (near the centre? a broad cluster? few real sources?) and whether
    hubness fixes help: centring (CL2N, SimpleShot) and CSLS (Conneau et al. 2018).
    """
    from collections import Counter

    P = l2n(d.protos)
    n = len(d.seen)
    tr, te, ev = d.idx("train"), d.idx("test", real_only=True), d.idx(eval_role, real_only=True)
    pred = classify(emb[ev], P, np.arange(n))
    goes: dict = defaultdict(Counter)
    for i, p in zip(ev, pred):
        goes[f"{d.rows[i]['source']}/{d.rows[i]['language']}"][d.seen[p]] += 1
    goes_to = {
        g: {k: round(v / sum(c.values()), 2) for k, v in c.most_common(3)} for g, c in sorted(goes.items())
    }
    both = np.concatenate([te, ev])
    y, p = d.y(both), classify(emb[both], P, np.arange(n))
    foreign = Counter(d.seen[q] for t, q in zip(y, p) if t != q)
    ytr = d.y(tr)
    centre = l2n(emb[tr].mean(0))
    real_src: dict = defaultdict(set)
    for i in tr:
        if d.rows[i]["source"] != "synth":
            real_src[d.rows[i]["language"]].add(d.rows[i]["source"])
    profile = {
        lang: {
            "foreign_lines": foreign.get(lang, 0),
            "cos_to_centre": round(float(P[c] @ centre), 3),
            "spread": round(float((emb[tr[ytr == c]] @ P[c]).mean()), 3),
            "real_sources": len(real_src[lang]),
        }
        for c, lang in enumerate(d.seen)
    }
    top = foreign.most_common(1)[0][0] if foreign else d.seen[0]

    def plain(X):
        return X @ P.T

    def centred(ref):
        mu = emb[ref].mean(0)
        Pc = l2n(P - mu)
        return lambda X: l2n(X - mu) @ Pc.T

    def csls(ref):
        r = np.sort(emb[ref] @ P.T, 0)[-csls_k:].mean(0)
        return lambda X: 2 * (X @ P.T) - r

    def without(c):
        def f(X):
            s = X @ P.T
            s[:, c] = -9.0
            return s

        return f

    unl = np.concatenate([te, ev])
    fixes = {
        "learned": plain,
        "centred on train (CL2N)": centred(tr),
        "centred on unlabelled test + holdout": centred(unl),
        "CSLS, train reference": csls(tr),
        "CSLS, unlabelled reference": csls(unl),
        f"{top} prototype removed (upper bound, not a fix)": without(d.lang_id[top]),
    }
    return {
        "goes_to": goes_to,
        "profile": profile,
        "top_sink": top,
        "fixes": {name: score_fn(d, emb, f, eval_role) for name, f in fixes.items()},
    }


# ------------------------------------------- T9: whitened space, budgeted gate


def whiten(d: Dump, x: np.ndarray, shrink: float = 0.01) -> np.ndarray:
    """``x`` in the metric of LDA / WCCN.

    Centred, multiplied by the inverse square root of the within-language
    covariance of the train rows (shrunk towards a multiple of the identity), then
    L2-normalised. Directions in which lines of one language vary little get
    stretched; a new source or language differs from the seen ones mostly along those.
    """
    tr = d.idx("train")
    y = d.y(tr)
    mu = x[tr].mean(0)
    res = np.concatenate([x[tr[y == c]] - x[tr[y == c]].mean(0) for c in np.unique(y)])
    cov = res.T @ res / len(res)
    cov = (1 - shrink) * cov + shrink * np.trace(cov) / len(cov) * np.eye(len(cov))
    w, v = np.linalg.eigh(cov)
    return l2n((x - mu) @ (v * w**-0.5) @ v.T)


def metric_spaces(d: Dump, shrink: float = 0.01) -> dict[str, np.ndarray]:
    """The spaces T9 compares.

    The embedding, the embedding whitened, and the embedding together with the
    backbone features (what the head threw away) whitened.
    """
    return {
        "embedding": d.emb,
        "whitened": whiten(d, d.emb, shrink),
        "whitened + features": whiten(d, np.concatenate([d.emb, l2n(d.feats)], 1), shrink),
    }


class Gate:
    """Seen languages keep the model's own classifier; bank prototypes claim lines past a bias.

    A bank prototype claims a line when, in ``space``, it is nearer than every
    seen-language mean by more than a bias; the bias is set so that the prototype
    claims ``budget`` of the real train lines. No label of the target is used for it.
    """

    def __init__(self, d: Dump, space: np.ndarray, budget: float):
        self.d, self.e, self.budget = d, space, budget
        self.seen = mean_bank(d, space)[0]
        self.ref = d.idx("train", real_only=True)
        self._ref_seen = (space[self.ref] @ self.seen.T).max(1)

    def base(self, idx) -> np.ndarray:
        return (self.d.emb[idx] @ self.d.protos.T).argmax(1)

    def claimed(self, idx, protos: np.ndarray):
        """(does the bank claim the row, which bank prototype claims it).

        Every prototype has its own bias: each may claim ``budget`` of the train lines.
        """
        ref = self.e[self.ref] @ protos.T - self._ref_seen[:, None]
        bias = -np.quantile(ref, 1 - self.budget, axis=0)
        m = self.e[idx] @ protos.T - (self.e[idx] @ self.seen.T).max(1, keepdims=True) + bias
        return m.max(1) > 0, m.argmax(1)

    def predict(self, idx, protos: np.ndarray, labels: np.ndarray) -> np.ndarray:
        take, who = self.claimed(idx, protos)
        return np.where(take, labels[who], self.base(idx))


def gated_curve(d: Dump, gate: Gate, target, label: int, shots, grows, episodes: int, rng) -> dict:
    """:func:`semi_curve` through a :class:`Gate`.

    Recall on ``target`` and the seen-test balanced accuracy with one bank
    prototype from k labelled lines, grown (``grows``) with the target's
    unlabelled lines as in T7.
    """
    test = d.idx("test", real_only=True)
    y_test = d.y(test)
    lab = np.array([label])
    out: dict = {"n": int(len(target))}
    for k in shots:
        if len(target) < k + 10:
            continue
        rec: dict = defaultdict(list)
        side: dict = defaultdict(list)
        for _ in range(episodes):
            sup, query = _page_split(d, target, k, rng)
            if not len(query):
                continue
            for g in grows:
                proto = grow_prototype(gate.e[sup], gate.e[query], g)[None]
                rec[g].append(float((gate.predict(query, proto, lab) == label).mean()))
                side[g].append(balanced(y_test, gate.predict(test, proto, lab)))
        for g in grows:
            if rec[g]:
                out[f"k{k}_g{g:g}"] = round(float(np.mean(rec[g])), 3)
                out[f"k{k}_g{g:g}_test"] = round(float(np.mean(side[g])), 4)
    return out


def gated_generalised(d: Dump, gate: Gate, eval_role: str, k: int, episodes: int, rng) -> dict:
    """:func:`generalised` through a :class:`Gate`.

    Every held-out language gets a k-shot prototype (support from one source,
    queries from the others).
    """
    by: dict[str, dict[str, list[int]]] = {lang: defaultdict(list) for lang in d.unseen}
    for i in d.idx("unseen", real_only=True):
        by[d.rows[i]["language"]][d.rows[i]["source"]].append(int(i))
    langs = [lang for lang in d.unseen if sum(map(len, by[lang].values())) > k + 5]
    if not langs:
        return {}
    q_seen = d.idx(("test", eval_role), real_only=True)
    y_seen = d.y(q_seen)
    test = d.idx("test", real_only=True)
    y_test = d.y(test)
    lab = len(d.seen) + np.arange(len(langs))
    a_seen, a_new, a_test = [], [], []
    per: dict = defaultdict(list)
    for _ in range(episodes):
        sq = [split_support(by[lang], k, True, rng) for lang in langs]
        protos = protos_of(gate.e, [s for s, _ in sq])
        a_seen.append(float((gate.predict(q_seen, protos, lab) == y_seen).mean()))
        a_test.append(balanced(y_test, gate.predict(test, protos, lab)))
        ok = 0
        for j, (_, q) in enumerate(sq):
            hit = gate.predict(np.array(q), protos, lab) == lab[j]
            per[langs[j]].append(float(hit.mean()))
            ok += int(hit.sum())
        a_new.append(ok / max(sum(len(q) for _, q in sq), 1))
    s, u = float(np.mean(a_seen)), float(np.mean(a_new))
    return {
        "seen": round(s, 4),
        "new": round(u, 4),
        "harmonic": round(2 * s * u / max(s + u, 1e-9), 4),
        "test": round(float(np.mean(a_test)), 4),
        "per_language": {lang: round(float(np.mean(v)), 3) for lang, v in per.items()},
    }


def gated_holdout(d: Dump, gate: Gate | None, targets: dict, eval_role: str, k: int, grow: float, episodes: int, rng) -> dict:
    """The whole holdout half when *every* holdout source has a bank prototype.

    Each prototype comes from k labelled lines of its source (``targets``:
    name -> (rows, label)). Balanced accuracy on the holdout lines that share no
    page with a support line, and on the seen test. ``gate=None`` is the plain
    bank of T4: the prototypes join the learned ones.
    """
    test = d.idx("test", real_only=True)
    y_test = d.y(test)
    lab = np.array([label for _, label in targets.values()])
    e = d.emb if gate is None else gate.e
    hold, side = [], []
    for _ in range(episodes):
        protos, queries = [], []
        for ix, _ in targets.values():
            sup, q = _page_split(d, ix, k, rng)
            protos.append(grow_prototype(e[sup], e[q], grow))
            queries.append(q)
        protos, q = np.stack(protos), np.concatenate(queries)
        if gate is None:
            bank, labels = np.concatenate([d.protos, protos]), np.concatenate([np.arange(len(d.seen)), lab])
            pred = lambda ix: classify(d.emb[ix], bank, labels)  # noqa: E731
        else:
            pred = lambda ix: gate.predict(ix, protos, lab)  # noqa: E731
        hold.append(balanced(d.y(q), pred(q)))
        side.append(balanced(y_test, pred(test)))
    return {eval_role: round(float(np.mean(hold)), 4), "test": round(float(np.mean(side)), 4)}


# ------------------------------------------------------------------------- report


def _bank_table(results: dict, eval_role: str) -> list[str]:
    groups = sorted({g for r in results.values() for g in r["groups"]})
    head = f"| variant | test bal. | {eval_role} bal. | " + " | ".join(groups) + " |"
    lines = [head, "|" + "---|" * (3 + len(groups))]
    for name, r in results.items():
        cells = " | ".join(str(r["groups"].get(g, "-")) for g in groups)
        lines.append(f"| {name} | {r['test']} | {r[eval_role]} | {cells} |")
    return lines


def _gen_table(results: dict) -> list[str]:
    lines = ["| variant | k | seen acc | new acc | harmonic |", "|---|---|---|---|---|"]
    for name, by_k in results.items():
        for k, g in by_k.items():
            if g:
                lines.append(f"| {name} | {k} | {g['seen']} | {g['new']} | {g['harmonic']} |")
    return lines


def render(m: dict) -> str:
    er = m["eval_role"]
    L = [
        "# Metric-learning pilot",
        "",
        f"- dump: `{m['dump']}`; holdout half: **{er}**",
        f"- seen languages: {', '.join(m['seen'])}; held-out: {', '.join(m['unseen']) or '-'}",
        f"- prototypes without training data, left out: {', '.join(m['untrained']) or '-'}",
        "- bal. = balanced accuracy (mean recall over languages); source columns = recall",
        "- frozen backbone: a gain here says a method has room to help, not how much",
        "",
        "## T1: prototypes per language (-> Sub-center ArcFace)",
        "",
        *_bank_table(m["T1"], er),
        "",
        "## T2: new languages together with the trained ones (-> Prototypical Networks)",
        "",
        "`learned` is the checkpoint's own prototypes (the 0.37 of the status doc);",
        "`mean` and `kmeans` are computed from train embeddings like the new languages' ones.",
        "",
        *_gen_table(m["T2"]),
        "",
        "## T3: source directions removed (-> source adversary)",
        "",
        f"- source guessable within a language: **{m['T3']['probe_before'][0]}** before, "
        f"**{m['T3']['probe_after'][0]}** after (majority baseline {m['T3']['probe_before'][1]})",
        "",
        *_bank_table(m["T3"]["banks"], er),
        "",
        *_gen_table(m["T3"]["generalised"]),
        "",
        "## T4: one prototype added from k labelled lines (prototype bank)",
        "",
        "Recall on the remaining lines of the target (never from a support page);",
        "`test` = seen-test balanced accuracy with the extra prototype (k = 10).",
        "",
        "| target | lines | k=0 | " + " | ".join(f"k={k}" for k in SHOTS) + " | test (k=10) |",
        "|---|---|---|" + "---|" * len(SHOTS) + "---|",
    ]
    for t, c in m["T4"].items():
        cells = " | ".join(str(c.get(f"k{k}", "-")) for k in SHOTS)
        L.append(f"| {t} | {c['n']} | {c['k0']} | {cells} | {c.get('k10_test', '-')} |")
    if m.get("T5"):
        L += [
            "",
            "## T5: new heads on the frozen backbone features (-> loss, hard negatives)",
            "",
            f"{m['T5_seeds']} seeds each, mean ± sd. Generalised = new languages with 5 shots.",
            "",
            f"| head | test bal. | {er} bal. | generalised new | generalised harmonic |",
            "|---|---|---|---|---|",
        ]
        for name, r in m["T5"].items():
            L.append(
                f"| {name} | {r['test']} | {r[er]} | {r['gen_new']} | {r['gen_harmonic']} |"
            )
    t6 = m["T6"]
    L += ["", "## T6: synthetic lines as the only data of a language", ""]
    if t6.get("cos_synth_real"):
        L += [
            "Cosine between the mean synthetic and the mean real embedding (seen languages):",
            "",
            ", ".join(f"{k} {v}" for k, v in t6["cos_synth_real"].items()),
            "",
        ]
    for key, r in t6.items():
        if key.startswith("synth"):
            per = ", ".join(f"{k} {v}" for k, v in r["new_per_language"].items())
            L.append(f"- {key[5:]} synthetic lines per prototype: new {r['new']} ({per}), seen {r['seen']}")
    if m.get("T7"):
        L += [
            "",
            "## T7: bank prototype grown with the source's unlabelled lines (semi-supervised)",
            "",
            "k labelled lines, then the prototype takes in the nearest g share of the",
            "target's unlabelled lines (g = 0 is T4). Assumes the pool is one source in one",
            "language; for held-out languages the pool holds only that language (optimistic).",
            "",
            "| target | k | " + " | ".join(f"g={g:g}" for g in GROWS) + f" | test (g={GROWS[-1]:g}) |",
            "|---|---|" + "---|" * len(GROWS) + "---|",
        ]
        for t, c in m["T7"].items():
            for k in SEMI_SHOTS:
                if f"k{k}_g0" not in c:
                    continue
                cells = " | ".join(str(c.get(f"k{k}_g{g:g}", "-")) for g in GROWS)
                L.append(f"| {t} | {k} | {cells} | {c.get(f'k{k}_g{GROWS[-1]:g}_test', '-')} |")
    if m.get("T8"):
        t8 = m["T8"]
        L += ["", "## T8: where the errors go (sink prototypes)", "", f"Holdout ({er}) lines go to:", ""]
        for g, to in t8["goes_to"].items():
            L.append(f"- {g}: " + ", ".join(f"{k} {v}" for k, v in to.items()))
        L += [
            "",
            "| prototype | other languages' lines taken (test + holdout) | cos to centre | spread | real train sources |",
            "|---|---|---|---|---|",
        ]
        for lang, p in sorted(t8["profile"].items(), key=lambda kv: -kv[1]["foreign_lines"]):
            L.append(
                f"| {lang} | {p['foreign_lines']} | {p['cos_to_centre']} | {p['spread']} | {p['real_sources']} |"
            )
        L += ["", "Hubness fixes:", "", *_bank_table(t8["fixes"], er)]
    if m.get("T9"):
        t9 = m["T9"]
        spaces = list(t9["curves"])
        L += [
            "",
            "## T9: bank in a whitened space, bias from a budget (-> LDA / WCCN metric)",
            "",
            "Seen languages keep the model's classifier. A bank prototype claims a line when",
            "it is nearer, in the given space, than every seen-language mean by more than a",
            "bias; the bias lets each prototype claim the given share (budget) of real train lines.",
            "`embedding` is the same gate without whitening; `+ unlabelled` grows the prototype",
            "as in T7 (g = 0.5) in the last space; `test` is the seen test with that prototype.",
        ]
        for b in t9["budgets"]:
            L += [
                "",
                f"Budget {b}:",
                "",
                "| target | k | " + " | ".join(spaces) + " | + unlabelled | test |",
                "|---|---|" + "---|" * (len(spaces) + 2),
            ]
            for t in t9["curves"][spaces[0]][b]:
                for k in GATE_SHOTS:
                    if f"k{k}_g0" not in t9["curves"][spaces[0]][b][t]:
                        continue
                    cells = " | ".join(str(t9["curves"][sp][b][t][f"k{k}_g0"]) for sp in spaces)
                    last = t9["curves"][spaces[-1]][b][t]
                    L.append(f"| {t} | {k} | {cells} | {last[f'k{k}_g0.5']} | {last[f'k{k}_g0.5_test']} |")
        L += [
            "",
            "New languages together with the seen ones, 5 shots each (as T2), through the gate:",
            "",
            "| space | budget | seen acc | new acc | per language | test bal. |",
            "|---|---|---|---|---|---|",
        ]
        for sp, by_b in t9["generalised"].items():
            for b, g in by_b.items():
                if g:
                    per = ", ".join(f"{k} {v}" for k, v in g["per_language"].items())
                    L.append(f"| {sp} | {b} | {g['seen']} | {g['new']} | {per} | {g['test']} |")
        L += [
            "",
            f"Every holdout source with a bank prototype from k labelled lines at once ({er} bal. / test bal.):",
            "",
            "| bank | " + " | ".join(f"k={k}" for k in GATE_SHOTS) + " |",
            "|---|" + "---|" * len(GATE_SHOTS),
        ]
        for name, by_k in t9["holdout"].items():
            cells = " | ".join(f"{by_k[str(k)][er]} / {by_k[str(k)]['test']}" for k in GATE_SHOTS)
            L.append(f"| {name} | {cells} |")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- main


def _mean_sd(xs) -> str:
    return f"{np.mean(xs):.3f} ± {np.std(xs):.3f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", required=True, help="<run>/pilot from lr_model.eval.pilot_embed")
    ap.add_argument("--final", action="store_true", help="evaluate on the final holdout half")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max-k", type=int, default=5, help="T1: up to this many prototypes")
    ap.add_argument("--heads", default=",".join(HEADS), help="T5 variants ('' = skip T5)")
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--head-steps", type=int, default=3000)
    ap.add_argument("--p-langs", type=int, default=17)
    ap.add_argument("--k-per-lang", type=int, default=8)
    ap.add_argument(
        "--budgets",
        default=",".join(f"{b:g}" for b in BUDGETS),
        help="T9: share of real train lines one bank prototype may claim",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    d = Dump(args.dump)
    er = "final" if args.final else "pilot"
    rng = np.random.default_rng(args.seed)
    emb = d.emb
    m: dict = {
        "dump": str(args.dump),
        "eval_role": er,
        "seen": d.seen,
        "unseen": d.unseen,
        "untrained": d.untrained,
    }
    log = lambda s: print(s, flush=True)  # noqa: E731

    log("T1 prototypes per language")
    banks = {"learned": learned_bank(d), "mean": mean_bank(d, emb)}
    for k in range(2, args.max_k + 1):
        banks[f"kmeans{k}"] = kmeans_bank(d, emb, k, args.seed)
    m["T1"] = {name: score_bank(d, emb, *b, er) for name, b in banks.items()}

    log("T2 generalised")
    m["T2"] = {
        name: {k: generalised(d, emb, *banks[name], er, k, args.episodes, rng) for k in GEN_SHOTS}
        for name in ("learned", "mean", "kmeans3" if args.max_k >= 3 else "mean")
    }

    log("T3 source removal")
    tr = d.idx("train", real_only=True)
    P = inlp(emb, d.rows, tr, seed=args.seed)
    emb_p = l2n(emb @ P)
    m["T3"] = {
        "probe_before": source_probe(emb, d.rows, tr, args.seed),
        "probe_after": source_probe(emb_p, d.rows, tr, args.seed),
        "banks": {
            "mean": m["T1"]["mean"],
            "mean, sources removed": score_bank(d, emb_p, *mean_bank(d, emb_p), er),
        },
        "generalised": {
            "mean": m["T2"]["mean"],
            "mean, sources removed": {
                k: generalised(d, emb_p, *mean_bank(d, emb_p), er, k, args.episodes, rng)
                for k in GEN_SHOTS
            },
        },
    }

    log("T4 adaptation curves")
    bank, lab = learned_bank(d)
    targets: dict[str, tuple[np.ndarray, int]] = {}
    ev = d.idx(er, real_only=True)
    for g in sorted({(d.rows[i]["source"], d.rows[i]["language"]) for i in ev}):
        ix = np.array([i for i in ev if (d.rows[i]["source"], d.rows[i]["language"]) == g])
        if len(ix) >= 30:
            targets[f"{g[0]}/{g[1]}"] = (ix, d.lang_id[g[1]])
    for lang in d.unseen:
        ix = d.idx("unseen", real_only=True, langs={lang})
        if len(ix) >= 30:
            targets[f"{lang} (held out)"] = (ix, len(d.seen))
    m["T4"] = {
        t: adapt_curve(d, emb, bank, lab, ix, label, SHOTS, args.episodes // 2, rng)
        for t, (ix, label) in targets.items()
    }

    heads = [h for h in args.heads.split(",") if h]
    m["T5"], m["T5_seeds"] = {}, args.head_seeds
    for h in heads:
        log(f"T5 head {h}")
        acc: dict[str, list[float]] = defaultdict(list)
        for s in range(args.head_seeds):
            e, b, lb = train_head(d, h, args.seed + s, args.head_steps, args.p_langs, args.k_per_lang)
            sc = score_bank(d, e, b, lb, er)
            g = generalised(d, e, b, lb, er, 5, args.episodes, rng)
            acc["test"].append(sc["test"])
            acc[er].append(sc[er])
            acc["gen_new"].append(g.get("new", 0.0))
            acc["gen_harmonic"].append(g.get("harmonic", 0.0))
        m["T5"][h] = {key: _mean_sd(v) for key, v in acc.items()}

    log("T6 synthetic prototypes")
    m["T6"] = synth_test(d, emb, bank, lab, er, rng)

    log("T7 semi-supervised bank")
    m["T7"] = {
        t: semi_curve(d, emb, bank, lab, ix, label, SEMI_SHOTS, GROWS, args.episodes // 2, rng)
        for t, (ix, label) in targets.items()
    }

    log("T8 sink prototypes")
    m["T8"] = sinks(d, emb, er)

    log("T9 whitened space, budgeted gate")
    spaces = metric_spaces(d)
    budgets = [b for b in args.budgets.split(",") if b]
    gates = {sp: {b: Gate(d, e, float(b)) for b in budgets} for sp, e in spaces.items()}
    last = list(spaces)[-1]
    hold_targets = {t: v for t, v in targets.items() if v[1] < len(d.seen)}
    n = args.episodes // 2
    m["T9"] = {
        "budgets": budgets,
        "curves": {
            sp: {
                b: {
                    t: gated_curve(d, g, ix, label, GATE_SHOTS, (0.0, 0.5) if sp == last else (0.0,), n, rng)
                    for t, (ix, label) in targets.items()
                }
                for b, g in by_b.items()
            }
            for sp, by_b in gates.items()
        },
        "generalised": {
            sp: {b: gated_generalised(d, g, er, 5, args.episodes, rng) for b, g in by_b.items()}
            for sp, by_b in gates.items()
        },
        "holdout": {
            "none (no labels)": {str(k): {er: m["T1"]["learned"][er], "test": m["T1"]["learned"]["test"]} for k in GATE_SHOTS},
            "plain (T4)": {str(k): gated_holdout(d, None, hold_targets, er, k, 0.0, n, rng) for k in GATE_SHOTS},
            "plain + unlabelled (T7)": {str(k): gated_holdout(d, None, hold_targets, er, k, 0.5, n, rng) for k in GATE_SHOTS},
            **{
                f"{last}, budget {b}" + (" + unlabelled" if g else ""): {
                    str(k): gated_holdout(d, gates[last][b], hold_targets, er, k, g, n, rng) for k in GATE_SHOTS
                }
                for b in budgets
                for g in (0.0, 0.5)
            },
        },
    }

    out = Path(args.dump)
    (out / f"pilot_{er}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (out / f"pilot_{er}.md").write_text(render(m), encoding="utf-8")
    print(render(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
