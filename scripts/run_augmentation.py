#!/usr/bin/env python3
"""Run the inpainting augmentation pipeline over manifest images.

Reads ``data/processed/manifest.jsonl``, samples up to ``--limit-per-lang``
images per source language, re-renders their text regions in a DIFFERENT
target language (per image, one target lang so the image label is unambiguous)
and writes:

* augmented images -> ``data/processed/augmented/images/...``
* manifest rows     -> ``data/processed/rows/augmented.jsonl`` (schema identical
  to the main manifest; ``source="augmented"``, ``language`` = target lang)

Then ``make data`` merges them into the manifest. Idempotent: skips rows whose
id is already in the rows file.

Run (CPU ok for mock detector; GPU box: --detector paddleocr --inpainter lama):
    uv run python scripts/run_augmentation.py --limit-per-lang 100
    uv run python scripts/run_augmentation.py --detector paddleocr --inpainter lama --limit 2000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from lr_model.augment.detect import get_detector  # noqa: E402
from lr_model.augment.inpaint import get_inpainter  # noqa: E402
from lr_model.augment.pipeline import PipelineConfig, process_image  # noqa: E402
from lr_model.augment.render import FontPool  # noqa: E402
from lr_model.augment.sentences import SentenceCorpus  # noqa: E402
from lr_model.data.build_manifest import PROCESSED_DIR, TARGET_LANGS  # noqa: E402
from lr_model.data.splits import load_manifest  # noqa: E402

AUG_IMAGES = PROCESSED_DIR / "augmented" / "images"
AUG_ROWS = PROCESSED_DIR / "rows" / "augmented.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(PROCESSED_DIR / "manifest.jsonl"))
    ap.add_argument("--limit-per-lang", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="global cap on images")
    ap.add_argument("--out", default=str(AUG_IMAGES))
    ap.add_argument("--detector", default="auto", choices=["auto", "paddleocr", "mock"])
    ap.add_argument("--inpainter", default="telea")
    ap.add_argument("--handwriting-prob", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--langs", default="", help="comma-separated source langs to process (default: all)"
    )
    args = ap.parse_args(argv)

    rows = load_manifest(args.manifest)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_lang[r["language"]].append(r)

    rng = random.Random(args.seed)
    selected: list[tuple[dict, str]] = []  # (row, target_lang)
    wanted = set(args.langs.split(",")) if args.langs else None
    for lang in sorted(by_lang):
        if wanted and lang not in wanted:
            continue
        pool = list(by_lang[lang])
        rng.shuffle(pool)
        for row in pool[: args.limit_per_lang]:
            others = [other for other in TARGET_LANGS if other != lang]
            selected.append((row, rng.choice(others)))
        if args.limit and len(selected) >= args.limit:
            break
    if args.limit:
        selected = selected[: args.limit]
    print(f"selected {len(selected)} images for augmentation")

    done_ids = set()
    if AUG_ROWS.exists():
        with AUG_ROWS.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = get_detector(args.detector)
    inpainter = (
        get_inpainter(args.inpainter, radius=4)
        if args.inpainter == "telea"
        else get_inpainter(args.inpainter)
    )
    corpus = SentenceCorpus(str(REPO_ROOT / "data" / "corpora"))
    font_pool = FontPool([str(REPO_ROOT / "assets" / "fonts"), str(REPO_ROOT / "data" / "fonts")])
    np_rng = np.random.default_rng(args.seed)

    AUG_ROWS.parent.mkdir(parents=True, exist_ok=True)
    n_ok = n_skip = 0
    with AUG_ROWS.open("a", encoding="utf-8") as rf:
        for row, target_lang in selected:
            aug_id = f"aug:{row['id']}:{target_lang}"
            if aug_id in done_ids:
                n_skip += 1
                continue
            img_path = PROCESSED_DIR / row["image"]
            cfg = PipelineConfig(
                input=str(img_path),
                out=str(out_dir),
                target_langs=[target_lang],
                limit=1,
                detector=args.detector,
                inpainter=args.inpainter,
                handwriting_prob=args.handwriting_prob,
                seed=args.seed,
            )
            records = process_image(img_path, cfg, detector, inpainter, corpus, font_pool, np_rng)
            ok = [r for r in records if r.get("status") == "ok"]
            if not ok:
                continue
            out_image = Path(ok[0]["out_image"])
            rel = (
                out_image.relative_to(PROCESSED_DIR)
                if str(out_image).startswith(str(PROCESSED_DIR))
                else Path("augmented") / "images" / out_image.name
            )
            texts = " ".join(r["new_text"] for r in ok)
            new_row = {
                "id": aug_id,
                "source": "augmented",
                "language": target_lang,
                "image": str(rel),
                "text": texts,
                "boxes": None,
                "width": row.get("width", 0),
                "height": row.get("height", 0),
            }
            rf.write(json.dumps(new_row, ensure_ascii=False) + "\n")
            n_ok += 1
            if n_ok % 50 == 0:
                rf.flush()
                print(f"  {n_ok} augmented rows written ({n_skip} skipped)")
    print(f"done: {n_ok} augmented rows, {n_skip} skipped -> {AUG_ROWS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
