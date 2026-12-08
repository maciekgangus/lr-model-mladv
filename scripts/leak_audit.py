"""Leak audit of the line-dataset splits -> ``<root>/splits/leak_audit.json``.

Checks, for test and holdout against train: synthetic lines outside train,
lines whose source page is also in train, byte-identical images, and lines whose
transcription also appears in train. A shared writer cannot be checked: line
sources have no writer ids.

    .venv/bin/python scripts/leak_audit.py --root data/lines_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

MIN_TEXT = 8  # shorter transcriptions (single words, numbers) repeat by chance


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", unicodedata.normalize("NFC", text).lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/lines_v2")
    root = Path(ap.parse_args().root)
    splits = {
        s: [json.loads(line) for line in open(root / "splits" / f"{s}.jsonl")]
        for s in ("train", "val", "test", "holdout")
    }
    train = splits["train"]
    md5 = lambda rel: hashlib.md5((root / rel).read_bytes()).hexdigest()  # noqa: E731
    train_hash = {md5(r["image"]) for r in train}
    train_pages = {r["parent_id"] for r in train}
    train_text = {
        norm(r["text"]) for r in train if r.get("text") and len(norm(r["text"])) >= MIN_TEXT
    }

    report = {
        "rows": {s: len(r) for s, r in splits.items()},
        "synthetic_outside_train": sum(
            r["source"] == "synth" for s in ("val", "test", "holdout") for r in splits[s]
        ),
    }
    for s in ("test", "holdout"):
        shared_text: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in splits[s]:
            if r.get("text") and len(norm(r["text"])) >= MIN_TEXT:
                shared_text[r["source"]][1] += 1
                shared_text[r["source"]][0] += norm(r["text"]) in train_text
        report[s] = {
            "page_also_in_train": sum(r["parent_id"] in train_pages for r in splits[s]),
            "identical_image_in_train": dict(
                Counter(r["language"] for r in splits[s] if md5(r["image"]) in train_hash)
            ),
            "text_also_in_train": {
                src: {"shared": a, "with_text": b}
                for src, (a, b) in sorted(shared_text.items())
                if a
            },
        }
    out = root / "splits" / "leak_audit.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
