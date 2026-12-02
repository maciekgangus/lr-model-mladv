#!/usr/bin/env python3
"""Generate synthetic handwriting-style lines for every training language.

Uses Tatoeba sentences (``data/corpora/sentences.jsonl``; build it with
``python -m lr_model.augment.sentences --download``) and the handwriting
fonts in ``assets/fonts`` (see ``lr_model.augment.synth_lines``). Nothing is
derived from dataset images, so there is no train/eval leakage. Writes images
to ``data/processed/images/augmented_synth/<lang>/`` and train-only rows
(``source="augmented_synth"``) to ``data/processed/rows/augmented_synth.jsonl``.

    .venv/bin/python scripts/run_synth_lines.py --per-lang 3000 --workers 16
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lr_model.augment.sentences import SentenceCorpus  # noqa: E402
from lr_model.augment.synth_lines import handwriting_fonts, render_synth_line  # noqa: E402
from lr_model.data.build_manifest import PROCESSED_DIR  # noqa: E402

SOURCE = "augmented_synth"
OUT_ROWS = PROCESSED_DIR / "rows" / f"{SOURCE}.jsonl"
_FONTS = None


def _task(args: tuple[str, str, int]) -> dict | None:
    """Render one sentence; returns a manifest row or None."""
    global _FONTS
    if _FONTS is None:
        _FONTS = handwriting_fonts([str(REPO_ROOT / "assets" / "fonts")])
    lang, text, seed = args
    img = render_synth_line(text, lang, _FONTS, np.random.default_rng(seed))
    if img is None:
        return None
    rid = f"synth-{lang}-{seed}"
    rel = Path("images") / SOURCE / lang / f"{rid}.jpg"
    (PROCESSED_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PROCESSED_DIR / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {
        "id": rid,
        "source": SOURCE,
        "language": lang,
        "image": str(rel),
        "text": text,
        "boxes": None,
        "width": img.shape[1],
        "height": img.shape[0],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--langs", default=None, help="comma list (default: languages in train)")
    ap.add_argument("--train", default=str(PROCESSED_DIR / "splits" / "train.jsonl"))
    ap.add_argument("--corpus", default=str(REPO_ROOT / "data" / "corpora"))
    ap.add_argument("--per-lang", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)

    if args.langs:
        langs = args.langs.split(",")
    else:
        with open(args.train, encoding="utf-8") as fh:
            langs = sorted({json.loads(line)["language"] for line in fh if line.strip()})
    corpus = SentenceCorpus(args.corpus)
    rng = random.Random(args.seed)
    tasks, seed = [], args.seed * 10_000_000
    for lang in langs:
        for _ in range(args.per_lang):
            seed += 1
            tasks.append((lang, corpus.sample(lang, rng, min_chars=8, max_chars=60), seed))
    print(f"{len(tasks)} tasks for {langs}")
    with Pool(args.workers) as pool:
        rows = [r for r in pool.imap_unordered(_task, tasks, chunksize=64) if r]
    rows.sort(key=lambda r: r["id"])
    OUT_ROWS.parent.mkdir(parents=True, exist_ok=True)
    with OUT_ROWS.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("per language:", dict(sorted(Counter(r["language"] for r in rows).items())))
    print(f"wrote {len(rows)} rows -> {OUT_ROWS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
