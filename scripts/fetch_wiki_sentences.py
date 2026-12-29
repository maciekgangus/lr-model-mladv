"""Sentences from Wikipedia (CC BY-SA 4.0) for the synthetic line generator.

Reads articles of ``wikimedia/wikipedia`` (2023-11-01 dump) through the
Hugging Face datasets-server API, 100 at a time from spread-out offsets, and
splits them into sentences of 8-160 characters. Writes JSON lines
``{"lang", "text", "src": "wikipedia:<lang>"}``.

    python scripts/fetch_wiki_sentences.py --out data/corpora/sentences_wiki.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia&config=20231101.{lang}&split=train&offset={off}&length=100"
LANGS = "ar bg cs da de el en es et fi fr he hi hu it ja ko lt nl pl pt ro ru sk sv th tr uk vi zh".split()
SPLIT = re.compile(r"(?<=[.!?。！？])\s*|\n+")


def sentences(text: str) -> list[str]:
    out = []
    for s in SPLIT.split(text):
        s = s.strip()
        if 8 <= len(s) <= 160 and not re.search(r"[{}|=<>\\[\]]|https?:", s):
            out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/corpora/sentences_wiki.jsonl")
    ap.add_argument("--per-lang", type=int, default=30000)
    ap.add_argument("--langs", nargs="*", default=LANGS)
    a = ap.parse_args()
    have: dict[str, int] = {}
    if Path(a.out).exists():
        for line in open(a.out, encoding="utf-8"):
            lang = json.loads(line)["lang"]
            have[lang] = have.get(lang, 0) + 1
    with open(a.out, "a", encoding="utf-8") as fh:
        for lang in a.langs:
            if have.get(lang, 0) >= a.per_lang * 0.8:
                continue  # done in an earlier run
            n, off, empty = have.get(lang, 0), 0, 0
            while n < a.per_lang and empty < 3:
                rows = None
                for attempt in range(6):  # 429 means slow down, not "no more articles"
                    try:
                        with urllib.request.urlopen(
                            API.format(lang=lang, off=off), timeout=60
                        ) as r:
                            rows = json.load(r)["rows"]
                        break
                    except Exception as e:  # noqa: BLE001 - back off, then retry
                        print(lang, off, e, flush=True)
                        time.sleep(30 * (attempt + 1))
                rows = rows or []
                for row in rows:
                    for s in sentences(row["row"]["text"])[:40]:
                        fh.write(
                            json.dumps(
                                {"lang": lang, "text": s, "src": f"wikipedia:{lang}"},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        n += 1
                empty = 0 if rows else empty + 1
                off += 7919  # a prime stride spreads the picks over the dump
                time.sleep(2.0)
            print(lang, n, flush=True)


if __name__ == "__main__":
    main()
