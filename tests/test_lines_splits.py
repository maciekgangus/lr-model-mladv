import json
from pathlib import Path

from lr_model.data.lines_splits import build, split_of


def test_holdout_unassigned_never_leaks_to_train(tmp_path: Path):
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    rows = [
        {
            "id": "c:1",
            "parent_id": "c:p1",
            "source": "catmus_modern_hw",
            "language": "de",
            "split": "unassigned",
            "text": "123",
        },
        {
            "id": "c:2",
            "parent_id": "c:p2",
            "source": "catmus_modern_hw",
            "language": "de",
            "split": "unassigned",
            "text": "Dies ist ein langer deutscher Satz",
        },
        {
            "id": "r:1",
            "parent_id": "r:p1",
            "source": "ru_hw_pages",
            "language": "ru",
            "split": "train",
            "text": "Привет мир это тест",
        },
        {
            "id": "t:1",
            "parent_id": "t:p1",
            "source": "th_hw_textdisjoint",
            "language": "th",
            "split": "train",
            "text": "ทดสอบภาษาไทย",
        },
        {
            "id": "i:1",
            "parent_id": "i:p1",
            "source": "iam_line",
            "language": "en",
            "split": "train",
            "text": "Hello world from IAM",
        },
    ]
    (rows_dir / "all.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out_dir = tmp_path / "splits_test"
    report = build(tmp_path, out_dir=out_dir)
    assert "catmus_modern_hw" not in str(report["train"])
    assert "catmus_modern_hw" not in str(report["val"])
    assert "catmus_modern_hw" not in str(report["test"])
    assert report["holdout"]["de"]["rows"] == 1
    assert "ru" not in report["train"]
    assert "th" not in report["train"]
    assert report["train"]["en"]["rows"] == 1
    assert split_of(rows[0]) is None
    assert split_of(rows[1]) == "holdout"
