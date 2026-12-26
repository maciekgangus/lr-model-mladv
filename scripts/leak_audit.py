"""Leak audit of a lines_v2 splits folder: source overlap, dropped sources, synth in eval, duplicate images, shared texts, shared pages."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from lr_model.data.lines import DROP_SOURCES

MIN_TEXT = 8


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", unicodedata.normalize("NFC", text).lower()).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/lines_v2")
    ap.add_argument("--splits-dir", default=None, help="splits dir (default: <root>/splits)")
    ap.add_argument("--skip-md5", action="store_true", help="skip slow image byte-hashing over NFS")
    args = ap.parse_args()
    root = Path(args.root)
    sdir = Path(args.splits_dir) if args.splits_dir else root / "splits"
    splits = {
        s: [json.loads(line) for line in open(sdir / f"{s}.jsonl", encoding="utf-8")]
        for s in ("train", "val", "test", "holdout")
    }
    train = splits["train"]
    md5 = lambda rel: hashlib.md5((root / rel).read_bytes()).hexdigest()  # noqa: E731
    train_hash = set() if args.skip_md5 else {md5(r["image"]) for r in train}
    train_pages = {r["parent_id"] for r in train if r.get("parent_id") is not None}
    train_text = {
        norm(r["text"]) for r in train if r.get("text") and len(norm(r["text"])) >= MIN_TEXT
    }

    holdout_srcs = {r["source"] for r in splits["holdout"]}
    all_srcs = {r["source"] for rows in splits.values() for r in rows}
    report = {
        "rows": {s: len(r) for s, r in splits.items()},
        "synthetic_outside_train": sum(
            r["source"] in ("synth", "synth_v2")
            for s in ("val", "test", "holdout")
            for r in splits[s]
        ),
        "holdout_sources_in_train": sorted(holdout_srcs & {r["source"] for r in splits["train"]}),
        "holdout_sources_in_val": sorted(holdout_srcs & {r["source"] for r in splits["val"]}),
        "holdout_sources_in_test": sorted(holdout_srcs & {r["source"] for r in splits["test"]}),
        "dropped_sources_present": sorted(all_srcs & set(DROP_SOURCES)),
    }
    for s in ("test", "holdout"):
        shared_text: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in splits[s]:
            if r.get("text") and len(norm(r["text"])) >= MIN_TEXT:
                shared_text[r["source"]][1] += 1
                shared_text[r["source"]][0] += norm(r["text"]) in train_text
        report[s] = {
            "page_also_in_train": sum(
                r.get("parent_id") is not None and r["parent_id"] in train_pages for r in splits[s]
            ),
            "identical_image_in_train": (
                "skipped"
                if args.skip_md5
                else dict(
                    Counter(r["language"] for r in splits[s] if md5(r["image"]) in train_hash)
                )
            ),
            "text_also_in_train": {
                src: {"shared": a, "with_text": b}
                for src, (a, b) in sorted(shared_text.items())
                if a
            },
        }
    out = sdir / "leak_audit.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    bad = (
        report["synthetic_outside_train"] > 0
        or bool(report["holdout_sources_in_train"])
        or bool(report["holdout_sources_in_val"])
        or bool(report["holdout_sources_in_test"])
        or bool(report["dropped_sources_present"])
        or report["test"]["page_also_in_train"] > 0
        or report["holdout"]["page_also_in_train"] > 0
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
