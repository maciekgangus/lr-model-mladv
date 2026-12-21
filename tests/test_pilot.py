"""Tests for the metric-learning pilot (lr_model.eval.pilot, pilot_embed) on a toy dump."""

import json

import numpy as np
import pytest

from lr_model.eval import pilot
from lr_model.eval.pilot_embed import part_of


def _toy_dump(tmp_path, n=40, dim=16, seed=0):
    """3 seen languages (aa, bb Latin; cc Greek), one held-out (dd).

    aa has two looks: an 'old' one only in the holdout, sitting next to bb.
    """
    rng = np.random.default_rng(seed)
    e = np.eye(dim)
    centre = {lang: e[i] for i, lang in enumerate(["aa", "bb", "cc", "dd"])}
    old_aa = 0.8 * centre["bb"] + e[6]  # closer to bb than to aa, but its own place
    rows, emb = [], []

    def add(lang, src, role, c, k):
        for j in range(k):
            v = c + 0.08 * rng.standard_normal(dim)
            rows.append(
                {
                    "id": f"{src}:{role}:{j}",
                    "parent_id": f"{src}:{role}:p{j // 4}",
                    "language": lang,
                    "source": src,
                    "role": role,
                }
            )
            emb.append(v / np.linalg.norm(v))

    for lang in ["aa", "bb", "cc"]:
        add(lang, f"{lang}_one", "train", centre[lang], n)
        add(lang, f"{lang}_two", "train", centre[lang] + 0.5 * e[8], n)
        add(lang, "synth", "train", centre[lang] + 0.5 * e[9], n)
        add(lang, f"{lang}_one", "test", centre[lang], n)
    add("aa", "aa_old", "pilot", old_aa, n)
    add("bb", "bb_hold", "pilot", centre["bb"], n)
    add("dd", "dd_one", "unseen", centre["dd"], n)
    add("dd", "dd_two", "unseen", centre["dd"], n)
    add("dd", "synth", "unseen", centre["dd"] + 0.5 * e[9], n)
    emb = np.array(emb, dtype=np.float32)
    protos = np.stack([centre[x] for x in ["aa", "bb", "cc"]]).astype(np.float32)
    np.savez_compressed(
        tmp_path / "arrays.npz",
        feats=emb,
        emb=emb,
        protos=protos,
        seen=np.array(["aa", "bb", "cc"]),
        unseen=np.array(["dd"]),
    )
    with (tmp_path / "rows.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return pilot.Dump(tmp_path)


def test_part_of_is_stable_and_splits_by_page():
    a = {"id": "x#1", "parent_id": "page-7"}
    b = {"id": "x#2", "parent_id": "page-7"}
    assert part_of(a) == part_of(b) == part_of(dict(a))
    parts = {part_of({"id": str(i), "parent_id": f"p{i}"}) for i in range(50)}
    assert parts == {"pilot", "final"}


def test_classify_takes_the_best_prototype_of_each_label():
    bank = pilot.l2n(np.array([[1.0, 0], [0, 1.0], [0.7, 0.7]]))
    lab = np.array([0, 1, 1])
    emb = pilot.l2n(np.array([[1.0, 0.05], [0.6, 0.8]]))
    assert pilot.classify(emb, bank, lab).tolist() == [0, 1]


def test_old_look_is_missed_and_one_added_prototype_finds_it(tmp_path):
    d = _toy_dump(tmp_path)
    bank, lab = pilot.learned_bank(d)
    target = d.idx("pilot", langs={"aa"})
    rng = np.random.default_rng(0)
    curve = pilot.adapt_curve(d, d.emb, bank, lab, target, d.lang_id["aa"], (5,), 10, rng)
    assert curve["k0"] < 0.2  # the old look of aa goes to bb
    assert curve["k5"] > 0.9  # five labelled lines fix it
    assert curve["k5_test"] > 0.9  # without stealing the seen test lines


def test_mean_bank_and_generalised_find_the_held_out_language(tmp_path):
    d = _toy_dump(tmp_path)
    rng = np.random.default_rng(0)
    g = pilot.generalised(d, d.emb, *pilot.mean_bank(d, d.emb), "pilot", 5, 10, rng)
    assert g["new"] > 0.9


def test_source_probe_sees_the_source_and_inlp_removes_it(tmp_path):
    d = _toy_dump(tmp_path)
    tr = d.idx("train", real_only=True)
    before, base = pilot.source_probe(d.emb, d.rows, tr)
    after, _ = pilot.source_probe(pilot.l2n(d.emb @ pilot.inlp(d.emb, d.rows, tr)), d.rows, tr)
    assert before > 0.9 and base == 0.5
    assert after < before - 0.2


def test_synthetic_prototype_report(tmp_path):
    d = _toy_dump(tmp_path)
    out = pilot.synth_test(d, d.emb, *pilot.learned_bank(d), "pilot", np.random.default_rng(0))
    assert set(out["cos_synth_real"]) == {"aa", "bb", "cc"}
    assert out["synth20"]["new_per_language"]["dd"] > 0.5


def test_grow_prototype_moves_towards_the_pool():
    sup = pilot.l2n(np.array([[1.0, 0.3, 0]]))
    pool = pilot.l2n(np.array([[1.0, 1.0, 0]] * 5 + [[0, 0, 1.0]] * 5))
    assert np.allclose(pilot.grow_prototype(sup, pool, 0.0), sup[0])
    grown = pilot.grow_prototype(sup, pool, 0.5)
    # takes in the near half of the pool, ignores the far one
    assert grown[1] > sup[0, 1] and abs(grown[2]) < 1e-6


def test_semi_curve_reports_every_shot_and_share(tmp_path):
    d = _toy_dump(tmp_path)
    bank, lab = pilot.learned_bank(d)
    target = d.idx("pilot", langs={"aa"})
    c = pilot.semi_curve(d, d.emb, bank, lab, target, d.lang_id["aa"], (1, 5), (0.0, 0.5), 6, np.random.default_rng(0))
    assert {"k1_g0", "k1_g0.5", "k5_g0", "k5_g0.5", "k5_g0.5_test"} <= set(c)
    assert c["k5_g0.5"] > 0.9


def test_sinks_finds_the_prototype_that_takes_foreign_lines(tmp_path):
    d = _toy_dump(tmp_path)
    s = pilot.sinks(d, d.emb, "pilot")
    assert s["top_sink"] == "bb"  # the old look of aa goes to bb
    assert s["goes_to"]["aa_old/aa"] == {"bb": 1.0}
    assert s["profile"]["aa"]["real_sources"] == 2
    assert "learned" in s["fixes"] and s["fixes"]["learned"]["test"] > 0.9


@pytest.mark.parametrize("variant", pilot.HEADS)
def test_every_head_trains_and_scores(tmp_path, variant):
    pytest.importorskip("torch")
    d = _toy_dump(tmp_path)
    emb, bank, lab = pilot.train_head(d, variant, seed=0, steps=300, p=3, k=4)
    assert emb.shape == (len(d.rows), 128)
    assert set(np.unique(lab)) == {0, 1, 2}
    assert pilot.score_bank(d, emb, bank, lab, "pilot")["test"] > 0.9


def test_main_writes_a_report(tmp_path):
    pytest.importorskip("torch")
    _toy_dump(tmp_path)
    args = ["--dump", str(tmp_path), "--episodes", "4", "--max-k", "3"]
    assert pilot.main(args + ["--heads", "arcface", "--head-seeds", "1", "--head-steps", "30"]) == 0
    text = (tmp_path / "pilot_pilot.md").read_text()
    assert "T1" in text and "T4" in text and "aa_old/aa" in text
    assert "T7" in text and "T8" in text and "T9" in text


def test_whiten_makes_the_within_language_scatter_round(tmp_path):
    d = _toy_dump(tmp_path)
    rng = np.random.default_rng(0)
    tr = d.idx("train")
    y = d.y(tr)
    x = rng.standard_normal((len(d.rows), 6)) * np.array([5, 1, 1, 1, 1, 0.2])
    x[tr] += 3 * np.eye(6)[y]
    w = pilot.whiten(d, x, shrink=0.0)
    assert np.allclose(np.linalg.norm(w, axis=1), 1)
    res = np.concatenate([w[tr[y == c]] - w[tr[y == c]].mean(0) for c in range(3)])
    sd = res.std(0)
    assert sd.max() / sd.min() < 2  # was 25 before whitening


def test_gate_keeps_its_budget_and_finds_the_old_look(tmp_path):
    d = _toy_dump(tmp_path)
    target = d.idx("pilot", langs={"aa"})
    gate = pilot.Gate(d, pilot.metric_spaces(d)["whitened + features"], budget=0.05)
    proto = pilot.l2n(gate.e[target[:5]].mean(0))[None]
    take, _ = gate.claimed(gate.ref, proto)
    assert take.mean() <= 0.05 + 1e-9  # the bank claims no more train lines than allowed
    assert (gate.predict(target[5:], proto, np.array([d.lang_id["aa"]])) == d.lang_id["aa"]).mean() > 0.9
    c = pilot.gated_curve(d, gate, target, d.lang_id["aa"], (5,), (0.0, 0.5), 6, np.random.default_rng(0))
    assert c["k5_g0"] > 0.9 and c["k5_g0.5"] > 0.9 and c["k5_g0_test"] > 0.9


def test_gated_generalised_and_holdout(tmp_path):
    d = _toy_dump(tmp_path)
    gate = pilot.Gate(d, pilot.metric_spaces(d)["whitened"], budget=0.05)
    g = pilot.gated_generalised(d, gate, "pilot", 5, 6, np.random.default_rng(0))
    assert g["new"] > 0.9 and g["test"] > 0.9 and set(g["per_language"]) == {"dd"}
    targets = {"aa_old/aa": (d.idx("pilot", langs={"aa"}), d.lang_id["aa"])}
    rng = np.random.default_rng(0)
    plain = pilot.gated_holdout(d, None, targets, "pilot", 5, 0.0, 6, rng)
    gated = pilot.gated_holdout(d, gate, targets, "pilot", 5, 0.0, 6, rng)
    assert plain["pilot"] > 0.9 and gated["pilot"] > 0.9 and gated["test"] > 0.9
