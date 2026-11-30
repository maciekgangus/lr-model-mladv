"""Per-language sentence corpora for text replacement.

Sources: Tatoeba per-language exports downloaded to
``data/corpora/tatoeba/<iso3>_sentences.tsv.bz2`` (``id \\t text``, CC-BY 2.0 FR),
consolidated into ``data/corpora/sentences.jsonl`` with records
``{"lang": <iso1>, "text": ..., "src": "tatoeba:<iso3>"|"udhr:<iso3>"|...}``.

:class:`SentenceCorpus` loads the jsonl (or streams the raw Tatoeba files as a
fallback) and samples a sentence for a target language with length bounds.

CLI to download the Tatoeba exports (``--download``) and (re)build the jsonl:
    uv run python -m lr_model.augment.sentences --download \
        --tatoeba-dir data/corpora/tatoeba --out data/corpora/sentences.jsonl
"""

from __future__ import annotations

import argparse
import bz2
import json
import random
import re
from pathlib import Path

# ISO 639-3 (Tatoeba dir) -> ISO 639-1 (our label space) — the 30 target langs
# plus extensions.
ISO3_TO_ISO1: dict[str, str] = {
    "eng": "en",
    "pol": "pl",
    "deu": "de",
    "fra": "fr",
    "spa": "es",
    "ita": "it",
    "por": "pt",
    "nld": "nl",
    "ces": "cs",
    "slk": "sk",
    "hun": "hu",
    "ron": "ro",
    "tur": "tr",
    "swe": "sv",
    "dan": "da",
    "fin": "fi",
    "est": "et",
    "lit": "lt",
    "rus": "ru",
    "ukr": "uk",
    "bul": "bg",
    "ell": "el",
    "cmn": "zh",
    "jpn": "ja",
    "kor": "ko",
    "hin": "hi",
    "tha": "th",
    "vie": "vi",
    "ara": "ar",
    "heb": "he",
    # extensions
    "ben": "bn",
    "tam": "ta",
    "kat": "ka",
    "hye": "hy",
    "fas": "fa",
    "urd": "ur",
    "srp": "sr",
    "lvv": "lv",
    "slv": "sl",
    "hrv": "hr",
}
ISO1_TO_ISO3 = {v: k for k, v in ISO3_TO_ISO1.items()}

TARGET_LANGS: list[str] = [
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

_URL_RE = re.compile(r"https?://|www\.|@")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_sentence(text: str, min_chars: int = 8, max_chars: int = 200) -> str | None:
    """Normalize a raw corpus line; return None if unusable for rendering."""
    t = _CTRL_RE.sub("", text).strip()
    t = re.sub(r"\s+", " ", t)
    if not (min_chars <= len(t) <= max_chars):
        return None
    if _URL_RE.search(t):
        return None
    if t.startswith(("#", "==", "-")):
        return None
    return t


class SentenceCorpus:
    """Lazy in-memory corpus: lang (iso1) -> list of sentences."""

    def __init__(self, root: str | Path = "data/corpora") -> None:
        self.root = Path(root)
        self._by_lang: dict[str, list[str]] | None = None

    def _load(self, per_lang_cap: int = 60_000) -> dict[str, list[str]]:
        if self._by_lang is not None:
            return self._by_lang
        by_lang: dict[str, list[str]] = {}
        jsonl = self.root / "sentences.jsonl"
        if jsonl.is_file():
            with jsonl.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    lang, text = rec.get("lang"), rec.get("text")
                    if lang and text:
                        by_lang.setdefault(lang, []).append(text)
        else:  # fallback: stream raw Tatoeba exports
            tatoeba = self.root / "tatoeba"
            if tatoeba.is_dir():
                for f in sorted(tatoeba.glob("*_sentences.tsv.bz2")):
                    iso3 = f.name.split("_")[0]
                    lang = ISO3_TO_ISO1.get(iso3)
                    if not lang:
                        continue
                    with bz2.open(f, "rt", encoding="utf-8", errors="ignore") as fh:
                        for line in fh:
                            # Tatoeba _sentences.tsv.bz2 = "id \t lang \t text"
                            # (_sentences_base = "id \t text") — text is the last field
                            parts = line.rstrip("\n").split("\t")
                            if len(parts) < 2:
                                continue
                            t = clean_sentence(parts[-1])
                            if t:
                                by_lang.setdefault(lang, []).append(t)
        for lang in by_lang:
            if len(by_lang[lang]) > per_lang_cap:
                by_lang[lang] = by_lang[lang][:per_lang_cap]
        self._by_lang = by_lang
        return by_lang

    def langs(self) -> list[str]:
        return sorted(self._load())

    def sample(
        self,
        lang: str,
        rng: random.Random | None = None,
        min_chars: int = 10,
        max_chars: int = 70,
    ) -> str:
        """Sample a sentence for ``lang`` within [min_chars, max_chars]."""
        rng = rng or random.Random()
        pool = self._load().get(lang)
        if not pool:
            available = ", ".join(self.langs()) or "<empty>"
            raise KeyError(f"no sentences for lang={lang!r}; available: {available}")
        for _ in range(500):
            s = rng.choice(pool)
            if min_chars <= len(s) <= max_chars:
                return s
        # bounds unreachable (e.g. very narrow quad → tiny max_chars): take the
        # shortest sentence available instead of an arbitrary long one
        return min(pool, key=len)


def build_sentences_jsonl(
    tatoeba_dir: str | Path,
    out_path: str | Path,
    per_lang_cap: int = 20_000,
    min_chars: int = 8,
    max_chars: int = 200,
    extra_files: list[tuple[str, Path]] | None = None,
) -> dict[str, int]:
    """Consolidate Tatoeba per-language exports (+ optional extra sources)
    into ``sentences.jsonl`` with records {lang, text, src}. Returns counts."""
    tatoeba_dir = Path(tatoeba_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with out_path.open("w", encoding="utf-8") as out:
        for f in sorted(tatoeba_dir.glob("*_sentences.tsv.bz2")):
            iso3 = f.name.split("_")[0]
            lang = ISO3_TO_ISO1.get(iso3)
            if not lang:
                continue
            n = 0
            seen: set[str] = set()
            with bz2.open(f, "rt", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if n >= per_lang_cap:
                        break
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 2:
                        continue
                    t = clean_sentence(parts[-1], min_chars, max_chars)
                    if t and t not in seen:
                        seen.add(t)
                        out.write(
                            json.dumps(
                                {"lang": lang, "text": t, "src": f"tatoeba:{iso3}"},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        n += 1
            counts[lang] = n
        for lang, path in extra_files or []:
            n = 0
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                t = clean_sentence(line, min_chars, max_chars)
                if t:
                    out.write(
                        json.dumps({"lang": lang, "text": t, "src": str(path)}, ensure_ascii=False)
                        + "\n"
                    )
                    n += 1
            counts[lang] = counts.get(lang, 0) + n
    return counts


TATOEBA_URL = "https://downloads.tatoeba.org/exports/per_language/{iso3}/{iso3}_sentences.tsv.bz2"


def download_tatoeba(tatoeba_dir: str | Path, iso3_codes: list[str] | None = None) -> dict:
    """Fetch Tatoeba per-language exports (skips files already present)."""
    import urllib.request

    out = Path(tatoeba_dir)
    out.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    for iso3 in iso3_codes or list(ISO3_TO_ISO1):
        dest = out / f"{iso3}_sentences.tsv.bz2"
        if dest.exists() and dest.stat().st_size > 0:
            status[iso3] = "cached"
            continue
        tmp = dest.with_suffix(".part")
        try:
            req = urllib.request.Request(
                TATOEBA_URL.format(iso3=iso3), headers={"User-Agent": "lr-model-corpus-fetch"}
            )
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(dest)
            status[iso3] = "ok"
        except Exception as e:  # noqa: BLE001 - one missing language must not stop the rest
            tmp.unlink(missing_ok=True)
            status[iso3] = f"error: {e}"
    return status


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Build data/corpora/sentences.jsonl from Tatoeba exports."
    )
    p.add_argument("--tatoeba-dir", default="data/corpora/tatoeba")
    p.add_argument("--out", default="data/corpora/sentences.jsonl")
    p.add_argument("--per-lang-cap", type=int, default=20_000)
    p.add_argument("--download", action="store_true", help="fetch Tatoeba exports first")
    args = p.parse_args(argv)
    if args.download:
        st = download_tatoeba(args.tatoeba_dir)
        bad = {k: v for k, v in st.items() if v.startswith("error")}
        print(f"tatoeba: {len(st) - len(bad)}/{len(st)} languages available; errors: {bad}")
    counts = build_sentences_jsonl(args.tatoeba_dir, args.out, args.per_lang_cap)
    total = sum(counts.values())
    print(f"wrote {args.out}: {total} sentences, {len(counts)} languages")
    for lang in sorted(counts):
        print(f"  {lang}: {counts[lang]}")


if __name__ == "__main__":
    main()
