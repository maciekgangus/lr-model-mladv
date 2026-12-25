import json

from lr_model.train.train import synth_rows


def test_even_share_and_shortfall(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("".join(json.dumps({"lang": "pl", "text": f"a{i}"}) + "\n" for i in range(100)))
    b.write_text("".join(json.dumps({"lang": "pl", "text": f"b{i}"}) + "\n" for i in range(3)))
    rows = synth_rows(["pl", "en"], 20, [a, b, tmp_path / "missing.jsonl"])
    texts = [r["text"] for r in rows]
    assert len(texts) == 20 and sum(t.startswith("b") for t in texts) == 3
    assert all(r["source"] == "synth_v2" and r["language"] == "pl" for r in rows)
