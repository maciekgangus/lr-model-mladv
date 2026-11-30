#!/usr/bin/env python3
"""Run the inpainting augmentation pipeline over manifest images.

Reads ``data/processed/manifest.jsonl``, samples up to ``--limit-per-lang``
images per source language, re-renders their text regions in a DIFFERENT
target language (per image, one target lang so the image label is unambiguous)
and writes:

* augmented images -> ``data/processed/images/augmented/...`` (manifest
  paths must start with ``images/``)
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
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lr_model.augment.detect import get_detector  # noqa: E402
from lr_model.augment.inpaint import get_inpainter  # noqa: E402
from lr_model.augment.pipeline import PipelineConfig, process_image  # noqa: E402
from lr_model.augment.render import FontPool  # noqa: E402
from lr_model.augment.sentences import SentenceCorpus  # noqa: E402
from lr_model.data.build_manifest import PROCESSED_DIR, TARGET_LANGS  # noqa: E402
from lr_model.data.splits import is_test_source, is_train_only_source, load_manifest  # noqa: E402

AUG_IMAGES = PROCESSED_DIR / "images" / "augmented"
AUG_ROWS = PROCESSED_DIR / "rows" / "augmented.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(PROCESSED_DIR / "manifest.jsonl"))
    ap.add_argument("--limit-per-lang", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="global cap on images")
    ap.add_argument("--out", default=str(AUG_IMAGES))
    ap.add_argument(
        "--detector", default="paddledet", choices=["auto", "paddledet", "paddleocr", "mock"]
    )
    ap.add_argument("--inpainter", default="telea")
    ap.add_argument("--max-quads", type=int, default=48, help="quads re-rendered per image")
    ap.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help="downscale inputs to this long side first (the model sees 384 px; "
        "full-res pages make detection + inpainting ~10x slower)",
    )
    ap.add_argument("--handwriting-prob", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--target-weighting",
        default="inverse",
        choices=["uniform", "inverse"],
        help="how to pick the target language: uniform, or ~1/count(lang) in the "
        "manifest so augmentation fills the thinnest classes first",
    )
    ap.add_argument(
        "--langs", default="", help="comma-separated source langs to process (default: all)"
    )
    args = ap.parse_args(argv)

    rows = load_manifest(args.manifest)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    seen_images: set[str] = set()
    for r in rows:
        # never augment test-only benchmark images (their derivatives would land
        # in train -> leakage) nor previous augmentation output; word-level rows
        # share one page image -> augment each page once
        if is_test_source(r["source"]) or is_train_only_source(r["source"]):
            continue
        if r["image"] in seen_images:
            continue
        seen_images.add(r["image"])
        by_lang[r["language"]].append(r)

    lang_counts = {lang: 0 for lang in TARGET_LANGS}
    for r in rows:
        if r["language"] in lang_counts:
            lang_counts[r["language"]] += 1

    def target_weight(lang: str) -> float:
        if args.target_weighting == "uniform":
            return 1.0
        return 1.0 / (lang_counts.get(lang, 0) + 50)  # +50: smooth, avoid inf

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
            weights = [target_weight(o) for o in others]
            selected.append((row, rng.choices(others, weights=weights, k=1)[0]))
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
    tmp_dir = PROCESSED_DIR / "augmented_tmp"  # downscaled inputs (outside images/)
    tmp_dir.mkdir(parents=True, exist_ok=True)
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
            src = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if src is None:
                continue
            if max(src.shape[:2]) > args.max_side:
                scale = args.max_side / max(src.shape[:2])
                src = cv2.resize(
                    src,
                    (round(src.shape[1] * scale), round(src.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )
                img_path = tmp_dir / f"{hashlib.sha1(aug_id.encode()).hexdigest()[:20]}.png"
                cv2.imwrite(str(img_path), src)
            cfg = PipelineConfig(
                input=str(img_path),
                out=str(out_dir),
                target_langs=[target_lang],
                limit=1,
                # erase-all wipes every quad: re-render all of them, otherwise
                # pages come out nearly blank under the target-language label
                max_quads_per_image=args.max_quads,
                detector=args.detector,
                inpainter=args.inpainter,
                handwriting_prob=args.handwriting_prob,
                seed=args.seed,
                out_stem=hashlib.sha1(aug_id.encode()).hexdigest()[:20],
            )
            records = process_image(img_path, cfg, detector, inpainter, corpus, font_pool, np_rng)
            ok = [r for r in records if r.get("status") == "ok"]
            if img_path.parent == tmp_dir:
                img_path.unlink(missing_ok=True)
            if not ok:
                continue
            out_image = Path(ok[0]["out_image"]).resolve()
            try:
                rel = out_image.relative_to(PROCESSED_DIR.resolve())
            except ValueError:
                print(f"  skip: output outside {PROCESSED_DIR}: {out_image}")
                continue
            if not str(rel).startswith("images/"):
                print(f"  skip: manifest paths must start with images/: {rel}")
                continue
            out_img = cv2.imread(str(out_image))
            if out_img is None:
                continue
            out_h, out_w = out_img.shape[:2]
            texts = " ".join(r["new_text"] for r in ok)
            new_row = {
                "id": aug_id,
                "source": "augmented",
                "language": target_lang,
                "image": str(rel),
                "text": texts,
                "boxes": None,
                "width": int(out_w),
                "height": int(out_h),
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
