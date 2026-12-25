from lr_model.train.train_metric import LangSourceBatchSampler


def _rows():
    rows = [{"language": "pl", "source": s} for s in ("a", "b") for _ in range(10)]
    rows += [{"language": "pl", "source": "synth_v2"} for _ in range(10)]
    rows += [{"language": "en", "source": "synth_v2"} for _ in range(10)]
    return rows


def test_synth_share_splits_each_language():
    rows = _rows()
    s = LangSourceBatchSampler(rows, {"pl": 0, "en": 1}, 2, 8, 5, synth_share=0.5)
    for batch in s:
        pl = [rows[i]["source"] for i in batch if rows[i]["language"] == "pl"]
        en = [rows[i]["source"] for i in batch if rows[i]["language"] == "en"]
        assert pl.count("synth_v2") == 4 and {"a", "b"} <= set(pl)
        assert en == ["synth_v2"] * 8  # synth only when a language has no real rows


def test_no_share_rotates_all_sources():
    rows = _rows()
    s = LangSourceBatchSampler(rows, {"pl": 0, "en": 1}, 2, 9, 3)
    for batch in s:
        pl = [rows[i]["source"] for i in batch if rows[i]["language"] == "pl"]
        assert sorted(set(pl)) == ["a", "b", "synth_v2"]
