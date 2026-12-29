"""Pre-render high-diversity synthetic handwriting lines (``synth_v3``) to disk.

Renders ``--per-lang`` lines per language across all 21 trained languages using
the expanded ``data/fonts_v3`` + ``data/fonts_v2`` + ``data/fonts`` font pool
(337+ fonts, 30-142 per script) and saves them under ``data/lines_v2/synth_v3/``
so training loads JPEGs directly (5-10x faster epochs) while still applying
online distortion, background/era swap, and photometric augmentation.

    PYTHONPATH=src /bakha/vhome/mlesniak/lr-model/.venv/bin/python scripts/build_synth_v3.py --per-lang 8000 --workers 32
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from lr_model.augment.synth_lines import handwriting_fonts, line_text, render_synth_line_v2
from lr_model.data.lines import OUT_DIR

TRAIN_LANGS = [
    "ar",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "es",
    "et",
    "fi",
    "fr",
    "he",
    "hi",
    "it",
    "ja",
    "ko",
    "pl",
    "pt",
    "ru",
    "sv",
    "vi",
    "zh",
]
FONT_DIRS = ["data/fonts_v3", "data/fonts_v2", "data/fonts", "assets/fonts"]
CORPORA = [
    "data/corpora/sentences.jsonl",
    "data/corpora/sentences_wiki.jsonl",
    "data/corpora/sentences_leipzig.jsonl",
]

_FONTS = None


def _init_worker(font_dirs: list[str]) -> None:
    global _FONTS
    _FONTS = handwriting_fonts(font_dirs)
    seen: dict[str, object] = {}
    for f in _FONTS.fonts:
        seen.setdefault(f.path.name, f)
    _FONTS.fonts = list(seen.values())


def _render_chunk(args: tuple[str, int, int, list[str], int]) -> list[dict]:
    lang, start_idx, count, texts, seed = args
    rng = np.random.default_rng(seed)
    out_dir = OUT_DIR / "synth_v3" / "images" / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    n_texts = len(texts)
    for k in range(count):
        idx = start_idx + k
        img = None
        lt = ""
        for _ in range(10):
            sent = texts[int(rng.integers(n_texts))]
            cand = line_text(sent, rng).strip()
            if len(cand) < 3:
                continue
            im = render_synth_line_v2(cand, lang, _FONTS, rng)
            if im is not None:
                img, lt = im, cand
                break
        if img is None:
            continue
        # Cap height at 96 px (matching data/lines_v2) for fast disk I/O
        h, w = img.shape[:2]
        if h > 96:
            nw = max(8, round(w * 96 / h))
            img = cv2.resize(img, (nw, 96), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        rel = f"synth_v3/images/{lang}/{idx:05d}.jpg"
        cv2.imwrite(str(OUT_DIR / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows.append(
            {
                "id": f"synth_disk:{lang}_{idx:05d}",
                "parent_id": f"synth_disk:{lang}_{idx:05d}",
                "source": "synth_disk",
                "language": lang,
                "split": "train",
                "kind": "line",
                "image": rel,
                "text": lt,
                "box": None,
                "width": w,
                "height": h,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-lang", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    texts: dict[str, list[str]] = {lang: [] for lang in TRAIN_LANGS}
    for cp in CORPORA:
        p = Path(cp)
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            lang = r.get("language") or r.get("lang")
            if lang in texts and r.get("text"):
                texts[lang].append(r["text"])
    print("Loaded corpus sentences:", {k: len(v) for k, v in texts.items()}, flush=True)

    # Split each language into chunks of 500 for smooth multiprocessing
    jobs = []
    chunk = 500
    for li, lang in enumerate(TRAIN_LANGS):
        if not texts[lang]:
            print(f"WARNING: no sentences for {lang}", flush=True)
            continue
        for start in range(0, a.per_lang, chunk):
            cnt = min(chunk, a.per_lang - start)
            jobs.append((lang, start, cnt, texts[lang], a.seed + li * 10000 + start))

    t0 = time.time()
    all_rows: list[dict] = []
    with Pool(a.workers, initializer=_init_worker, initargs=(FONT_DIRS,)) as pool:
        for i, chunk_rows in enumerate(pool.imap_unordered(_render_chunk, jobs), 1):
            all_rows.extend(chunk_rows)
            if i % 20 == 0 or i == len(jobs):
                print(
                    f"  progress {i}/{len(jobs)} chunks ({len(all_rows)} lines) "
                    f"in {time.time() - t0:.1f}s",
                    flush=True,
                )

    out_jsonl = OUT_DIR / "synth_v3" / "rows.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Done: wrote {len(all_rows)} rows -> {out_jsonl} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
