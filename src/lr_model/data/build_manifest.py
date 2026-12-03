"""Build ``data/processed/manifest.jsonl`` from per-source row files.

The downloader (``scripts/download_p0.py``) writes manifest rows to
``data/processed/rows/<source>.jsonl`` and normalized images to
``data/processed/images/<source>/...``. This module merges, validates and
deduplicates them into a single ``data/processed/manifest.jsonl``.

Row schema::

    {"id": str, "source": str, "language": str,          # ISO 639-1 of the 30 targets
     "image": str,                                       # relative to data/processed
     "text": str | null,                                 # optional transcription
     "boxes": [[[x, y], ... 4 pts]] | null,              # optional word-level quads
     "width": int, "height": int}

Run via ``make data`` -> ``uv run python -m lr_model.data.build_manifest``.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
ROWS_DIR = PROCESSED_DIR / "rows"
MANIFEST_PATH = PROCESSED_DIR / "manifest.jsonl"

TARGET_LANGS = [
    "en",
    "pl",
    "de",
    "fr",
    "es",
    "it",
    "pt",
    "nl",
    "cs",
    "sk",
    "hu",
    "ro",
    "tr",
    "sv",
    "da",
    "fi",
    "et",
    "lt",
    "ru",
    "uk",
    "bg",
    "el",
    "zh",
    "ja",
    "ko",
    "hi",
    "th",
    "vi",
    "ar",
    "he",
]
TARGET_SET = set(TARGET_LANGS)

REQUIRED_KEYS = {"id", "source", "language", "image", "width", "height"}

# Unicode script (first word of unicodedata.name) that a transcription in each
# language is expected to be written in. Used to catch mislabelled rows.
_LATIN_LANGS = "en pl de fr es it pt nl cs sk hu ro tr sv da fi et lt vi".split()
LANG_SCRIPTS: dict[str, set[str]] = {
    **{lang: {"LATIN"} for lang in _LATIN_LANGS},
    "ru": {"CYRILLIC"},
    "uk": {"CYRILLIC"},
    "bg": {"CYRILLIC"},
    "el": {"GREEK"},
    "zh": {"CJK"},
    "ja": {"CJK", "HIRAGANA", "KATAKANA"},
    "ko": {"HANGUL", "CJK"},
    "hi": {"DEVANAGARI"},
    "th": {"THAI"},
    "ar": {"ARABIC"},
    "he": {"HEBREW"},
}

# Sources whose per-row language label is unreliable -> excluded entirely.
# pl_pages (brezgis/samogita-records): Lithuanian parish registers written in
# Russian, Lithuanian *or* Polish (dataset card: language [ru, lt, pl]).
# Re-uploads of a dataset already present under another source name (100 % /
# subset transcription overlap, found by :func:`cross_source_overlap`): keeping
# them would leak the same images across splits and fake a second source.
#   ar_khatt_lines = khatt_lines (KHATT), de_fhswf_lines = de_lines (fhswf),
#   th_hw_textdisjoint is a re-split of thai_lines; ru_hw_pages (no transcripts)
#   contains HWR200 page photos (identical normalised image hashes + dimensions).
DUPLICATE_SOURCES = {"ar_khatt_lines", "de_fhswf_lines", "th_hw_textdisjoint", "ru_hw_pages"}
# Not handwriting: hi_lines (hari31416/hindi-english-line-ocr) is rendered
# *printed* text (Devanagari + English lines) - a "printed = hi" shortcut.
NOT_HANDWRITING_SOURCES = {"hi_lines"}
DROP_SOURCES = {"pl_pages"} | DUPLICATE_SOURCES | NOT_HANDWRITING_SOURCES
OVERLAP_MIN_CHARS = 12  # shorter transcriptions (single words) collide by chance
OVERLAP_MAX_FRAC = 0.2  # flag a source pair sharing more than this fraction of texts

# (source, dominant script of the transcription) -> corrected language.
# Mixed-language sources go here; empty since hi_lines (printed) was dropped.
RELABEL_BY_SCRIPT: dict[tuple[str, str], str] = {}


def dominant_script(text: str) -> str | None:
    """Most frequent Unicode script among the letters of ``text`` (None if no letters)."""
    counts: Counter[str] = Counter()
    for ch in text:
        if ch.isalpha():
            counts[unicodedata.name(ch, "UNKNOWN").split()[0]] += 1
    return counts.most_common(1)[0][0] if counts else None


def clean_rows(rows: list[dict]) -> tuple[list[dict], Counter]:
    """Drop / relabel rows whose label contradicts their source or transcription.

    Rows without a transcription are kept (nothing to check against). Returns
    ``(kept_rows, Counter of actions)``; relabelled rows are copies.
    """
    stats: Counter[str] = Counter()
    kept: list[dict] = []
    for row in rows:
        if row["source"] in DROP_SOURCES:
            stats[f"drop_source:{row['source']}"] += 1
            continue
        text = row.get("text")
        if text:
            script = dominant_script(text)
            if script is None:
                stats["drop_no_letters"] += 1
                continue
            if script not in LANG_SCRIPTS.get(row["language"], {script}):
                new_lang = RELABEL_BY_SCRIPT.get((row["source"], script))
                if new_lang:
                    row = {**row, "language": new_lang}
                    stats[f"relabel:{row['source']}->{new_lang}"] += 1
                else:
                    stats["drop_script_mismatch"] += 1
                    continue
        kept.append(row)
    return kept, stats


def drop_orphans(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop derived rows (``parent_id`` str or list) whose parent is not in ``rows``.

    Augmentations of a dropped source would otherwise keep its look in train.
    """
    ids = {r["id"] for r in rows}

    def parents(r):
        pid = r.get("parent_id")
        return pid if isinstance(pid, list) else [pid] if pid else []

    kept = [r for r in rows if all(q in ids for q in parents(r))]
    return kept, len(rows) - len(kept)


def validate_row(row: dict, *, check_image: bool = True) -> list[str]:
    """Return a list of schema violations for one manifest row (empty = OK)."""
    errs: list[str] = []
    missing = REQUIRED_KEYS - row.keys()
    if missing:
        errs.append(f"missing keys: {sorted(missing)}")
        return errs
    if not isinstance(row["id"], str) or not row["id"]:
        errs.append("id must be a non-empty string")
    if not isinstance(row["source"], str) or not row["source"]:
        errs.append("source must be a non-empty string")
    if row["language"] not in TARGET_SET:
        errs.append(f"language {row['language']!r} not one of the 30 target languages")
    if not isinstance(row["image"], str) or not row["image"].startswith("images/"):
        errs.append("image must be a relative path starting with 'images/'")
    elif check_image and not (PROCESSED_DIR / row["image"]).exists():
        errs.append(f"image file missing: {row['image']}")
    if "text" in row and row["text"] is not None and not isinstance(row["text"], str):
        errs.append("text must be a string or null")
    if "boxes" in row and row["boxes"] is not None:
        boxes = row["boxes"]
        if not isinstance(boxes, list) or not all(
            isinstance(q, list)
            and len(q) == 4
            and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in q)
            for q in boxes
        ):
            errs.append("boxes must be a list of quads (4 points x [x, y])")
    for dim in ("width", "height"):
        v = row[dim]
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            errs.append(f"{dim} must be a positive int, got {v!r}")
    return errs


def _n_dropped(stats: Counter) -> int:
    """Number of rows removed (not relabelled) by :func:`clean_rows`."""
    return sum(v for k, v in stats.items() if k.startswith("drop"))


def iter_row_files() -> list[Path]:
    if not ROWS_DIR.exists():
        return []
    return sorted(ROWS_DIR.glob("*.jsonl"))


def _norm_text(text: str | None) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def cross_source_overlap(rows: list[dict]) -> list[tuple[str, str, str, float]]:
    """Same-language source pairs that share many transcriptions.

    Returns ``(language, source_a, source_b, frac)`` where ``frac`` is the
    shared-text count over the smaller source's distinct texts, for pairs above
    :data:`OVERLAP_MAX_FRAC` - almost always the same dataset uploaded twice.
    """
    texts: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in rows:
        t = _norm_text(r.get("text"))
        if len(t) >= OVERLAP_MIN_CHARS and not r["source"].startswith("augmented"):
            texts[(r["language"], r["source"])].add(t)
    by_lang: dict[str, list[str]] = defaultdict(list)
    for lang, src in texts:
        by_lang[lang].append(src)
    out = []
    for lang, srcs in sorted(by_lang.items()):
        srcs.sort()
        for i, a in enumerate(srcs):
            for b in srcs[i + 1 :]:
                ta, tb = texts[(lang, a)], texts[(lang, b)]
                frac = len(ta & tb) / min(len(ta), len(tb))
                if frac > OVERLAP_MAX_FRAC:
                    out.append((lang, a, b, round(frac, 3)))
    return out


def build_manifest(*, check_images: bool = True, verbose: bool = True) -> dict:
    """Merge rows/*.jsonl into manifest.jsonl. Returns summary stats."""
    rows: list[dict] = []
    seen: set[str] = set()
    n_bad = 0
    for path in iter_row_files():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    n_bad += 1
                    continue
                if row.get("id") in seen:
                    continue
                seen.add(row["id"])
                rows.append(row)
    # fill missing width/height lazily via PIL when possible
    try:
        from PIL import Image

        for row in rows:
            if not isinstance(row.get("width"), int) or row.get("width", 0) <= 0:
                p = PROCESSED_DIR / row["image"]
                if p.exists():
                    with Image.open(p) as img:
                        row["width"], row["height"] = img.size
    except Exception:  # noqa: BLE001 - PIL optional at manifest time
        pass
    errs_total = 0
    kept: list[dict] = []
    for row in rows:
        errs = validate_row(row, check_image=check_images)
        if errs:
            errs_total += 1
            continue
        kept.append(row)
    kept, clean_stats = clean_rows(kept)
    kept, n_orphans = drop_orphans(kept)
    if n_orphans:
        clean_stats["drop_orphan_augmentation"] = n_orphans
    overlaps = cross_source_overlap(kept)
    if overlaps:
        raise ValueError(
            "sources share transcriptions (duplicate datasets?) - add one of each pair "
            f"to DUPLICATE_SOURCES: {overlaps}"
        )
    kept.sort(key=lambda r: (r["source"], r["language"], r["id"]))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    per_lang = Counter(r["language"] for r in kept)
    per_source = Counter(r["source"] for r in kept)
    summary = {
        "rows": len(kept),
        "dropped_invalid": errs_total,
        "duplicates_removed": len(rows) - len(kept) - errs_total - _n_dropped(clean_stats),
        "cleaning": dict(sorted(clean_stats.items())),
        "per_language": dict(sorted(per_lang.items())),
        "per_source": dict(sorted(per_source.items())),
        "missing_languages": [lang for lang in TARGET_LANGS if lang not in per_lang],
    }
    if verbose:
        print(f"manifest: {MANIFEST_PATH}")
        print(
            f"rows: {summary['rows']} (dropped {errs_total} invalid, "
            f"{summary['duplicates_removed']} dupes)"
        )
        print("cleaning:", json.dumps(summary["cleaning"]))
        print("per language:", json.dumps(summary["per_language"]))
        print("missing languages:", summary["missing_languages"])
        print("per source:", json.dumps(summary["per_source"]))
    return summary


def main(argv: list[str] | None = None) -> int:
    build_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
