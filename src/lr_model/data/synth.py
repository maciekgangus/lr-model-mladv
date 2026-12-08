"""Synthetic handwriting lines for ``data/lines_v2`` (source ``synth``, train only).

Real handwriting covers the languages very unevenly (el, ja and ko have a few
hundred lines, et and nl one source each). This renders corpus sentences
(``data/corpora/sentences.jsonl``, Tatoeba) with simulated handwriting
(:mod:`lr_model.augment.handwriting`) so that every language gets text in many
hands:

* the font is drawn uniformly from *every* handwriting font whose cmap covers
  the text (``assets/fonts`` + ``data/fonts``), not the single best-ranked one;
* 1-3 sentences per line, so short corpora still give many distinct lines;
* the page is a real background from every source (``data/processed/backgrounds``)
  or synthetic paper, the ink colour and stroke softness are random;
* the line then goes through :func:`lr_model.data.lines.clean_crop`, exactly
  like the real lines, so "synthetic" is not a different format.

    .venv/bin/python -m lr_model.data.synth --limit 5      # quick look
    .venv/bin/python -m lr_model.data.synth --workers 16   # full plan (SYNTH_PER_LANG)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from lr_model.augment.handwriting import HandwritingStyle, render_handwriting_layer
from lr_model.augment.render import FontPool
from lr_model.augment.synth_lines import paper_background
from lr_model.data.build_manifest import PROCESSED_DIR, REPO_ROOT
from lr_model.data.lines import OUT_DIR, clean_crop

FONT_DIRS = [REPO_ROOT / "assets" / "fonts", REPO_ROOT / "data" / "fonts"]
# printed-looking faces among the downloaded fonts
NOT_HANDWRITING = ("noto", "didactgothic", "kurale", "suezone", "kodchasan")
CORPUS = REPO_ROOT / "data" / "corpora" / "sentences.jsonl"
BG_DIR = PROCESSED_DIR / "backgrounds"
NO_SPACE = {"zh", "ja", "th"}  # scripts written without spaces between sentences
INKS = [  # RGB: black, blue-black, blue, sepia, pencil grey, violet
    (20, 20, 20),
    (15, 25, 70),
    (25, 45, 140),
    (80, 50, 25),
    (95, 95, 95),
    (60, 30, 110),
]
# lines per language: the weakest real coverage gets the most synthetic text
SYNTH_PER_LANG = {"el": 30000, "ja": 30000, "ko": 30000, "ar": 20000, "he": 20000, "hi": 20000}
SYNTH_DEFAULT = 12000

_FONTS: list | None = None
_BGS: list[Path] = []
_OUT = OUT_DIR


def _init(out: Path = OUT_DIR) -> None:
    global _FONTS, _BGS, _OUT
    _OUT = Path(out)
    pool = FontPool([d for d in FONT_DIRS if d.is_dir()])
    _FONTS = [f for f in pool.fonts if not any(k in f.path.name.lower() for k in NOT_HANDWRITING)]
    # dark backgrounds (photos, white-on-black sources) would hide the ink;
    # light-on-dark text comes from the online polarity augmentation instead
    _BGS = [
        p
        for p in sorted(BG_DIR.glob("*.jpg"))
        if np.median(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) >= 110
    ]


def _background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """RGB page: a random real background crop (60 %) or synthetic paper."""
    if _BGS and rng.random() < 0.6:
        img = cv2.imread(str(_BGS[int(rng.integers(len(_BGS)))]), cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            bh, bw = img.shape[:2]
            s = min(1.0, bh / h, bw / w) * rng.uniform(0.5, 1.0)  # crop that scales up to (h, w)
            ch, cw = max(2, int(h * s)), max(2, int(w * s))
            y, x = int(rng.integers(0, bh - ch + 1)), int(rng.integers(0, bw - cw + 1))
            return cv2.resize(img[y : y + ch, x : x + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    return paper_background(h, w, rng)


def render_line(text: str, lang: str, rng: np.random.Generator) -> tuple[np.ndarray, str] | None:
    """(BGR clean line, font file name) or None when no font covers ``text``."""
    fonts = [f for f in _FONTS if f.covers(text)]
    if not fonts:
        return None
    font = fonts[int(rng.integers(len(fonts)))]
    h = int(rng.integers(48, 120))
    w = int(np.clip(h * 0.6 * len(text) * rng.uniform(0.8, 1.3), h * 2, h * 40))
    style = HandwritingStyle(
        rot_deg=rng.uniform(0.5, 6),
        scale_jitter=rng.uniform(0.02, 0.12),
        offset_jitter=rng.uniform(0.01, 0.05),
        spacing_jitter=rng.uniform(0.02, 0.08),
        baseline_curve=rng.uniform(0.0, 0.12),
        slant=float(np.tan(np.radians(rng.uniform(-15, 15)))),
        bleed_sigma=rng.uniform(0.2, 1.2),
        bleed_noise=rng.uniform(0.0, 0.3),
    )
    ink = INKS[int(rng.integers(len(INKS)))]
    # 0.55 of the line height leaves room for tall ascenders and descenders
    layer = render_handwriting_layer(
        text, str(font.path), w, h, ink, lang, style, rng, size_frac=0.55
    )
    alpha = layer[..., 3:4].astype(np.float32) / 255.0 * rng.uniform(0.7, 1.0)
    if alpha.max() < 0.2:
        return None
    pad_y, pad_x = int(h * rng.uniform(0.1, 0.5)), int(h * rng.uniform(0.1, 0.6))
    bg = _background(h + 2 * pad_y, w + 2 * pad_x, rng)
    roi = bg[pad_y : pad_y + h, pad_x : pad_x + w].astype(np.float32)
    bg[pad_y : pad_y + h, pad_x : pad_x + w] = (roi * (1 - alpha) + layer[..., :3] * alpha).astype(
        np.uint8
    )
    line = clean_crop(cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
    return None if line is None else (line, font.path.name)


def make_text(sentences: list[str], lang: str, rng: np.random.Generator) -> str:
    """1-3 random corpus sentences joined, at most ~80 characters."""
    out = sentences[int(rng.integers(len(sentences)))]
    for _ in range(int(rng.integers(0, 3))):
        nxt = sentences[int(rng.integers(len(sentences)))]
        if len(out) + len(nxt) > 80:
            break
        out += ("" if lang in NO_SPACE else " ") + nxt
    return out


def _job(args: tuple[str, str, int]) -> dict | None:
    lang, text, seed = args
    got = render_line(text, lang, np.random.default_rng(seed))
    if got is None:
        return None
    line, font = got
    rel = f"images/synth/{lang}/{seed}.jpg"
    path = _OUT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), line, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {
        "id": f"synth:{lang}-{seed}",
        "parent_id": None,
        "source": "synth",
        "language": lang,
        "split": "train",
        "kind": "line",
        "image": rel,
        "text": text,
        "font": font,
        "box": None,
        "width": line.shape[1],
        "height": line.shape[0],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--langs", default=None, help="comma list (default: languages present in lines_v2)"
    )
    ap.add_argument("--limit", type=int, default=None, help="lines per language (quick look)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    corpus: dict[str, list[str]] = defaultdict(list)
    for line in CORPUS.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("text"):
            corpus[r["lang"]].append(r["text"].strip())
    if args.langs:
        langs = args.langs.split(",")
    else:  # every language with real handwriting (rows of finished and running sources)
        langs = sorted(
            {
                json.loads(next(iter(f.open(encoding="utf-8"))))["language"]
                for f in (Path(args.out) / "rows").glob("*.jsonl")
                if f.stem != "synth" and f.stat().st_size
            }
        )
        langs = sorted(set(langs) | set(SYNTH_PER_LANG))
    rng = np.random.default_rng(args.seed)
    jobs = []
    for lang in langs:
        if not corpus.get(lang):
            print(json.dumps({"lang": lang, "skipped": "no corpus"}), flush=True)
            continue
        n = args.limit or SYNTH_PER_LANG.get(lang, SYNTH_DEFAULT)
        base = int(rng.integers(1 << 40))
        # ~15 % spare: lines whose text no font covers are skipped
        jobs += [
            (lang, make_text(corpus[lang], lang, rng), base + i) for i in range(int(n * 1.15) + 2)
        ]
    rows, t0 = defaultdict(list), time.time()
    with Pool(args.workers, initializer=_init, initargs=(args.out,)) as pool:
        for r in pool.imap_unordered(_job, jobs, chunksize=16):
            if r is None:
                continue
            want = args.limit or SYNTH_PER_LANG.get(r["language"], SYNTH_DEFAULT)
            if len(rows[r["language"]]) < want:
                rows[r["language"]].append(r)
    out = Path(args.out) / "rows" / "synth.jsonl.tmp"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for lang in sorted(rows):
            for r in rows[lang]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out.rename(out.with_suffix(""))
    fonts = {lang: len({r["font"] for r in rs}) for lang, rs in rows.items()}
    print(
        json.dumps(
            {
                "lines": {k: len(v) for k, v in rows.items()},
                "fonts": fonts,
                "secs": round(time.time() - t0),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
