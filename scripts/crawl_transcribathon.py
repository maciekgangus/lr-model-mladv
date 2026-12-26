"""Download handwritten 20th-century pages from Europeana Transcribathon.

The public API lists every current transcription with its language. For the
languages below, this reads each item record, keeps the ones whose category is
``Handwritten`` and whose date is 1900 or later, and saves the page image to
``data/raw/tb_<lang>/pages/<story>_<item>.jpg`` with its text in
``pages.jsonl``. At most ``--per-lang`` pages per language and ``--per-story``
pages per story (a story is usually one writer). One request a second.

    python scripts/crawl_transcribathon.py --langs it da
"""

from __future__ import annotations

import argparse
import json
import random
import ssl
import time
import urllib.request
from pathlib import Path

API = "https://europeana.transcribathon.eu/wp-content/themes/transcribathon/requests/api.php"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
LANGS = ["it", "da", "et", "sv", "el", "nl", "sk", "ro", "lt", "bg", "hu", "tr"]
# The IIIF host serves an incomplete certificate chain; the images are public.
INSECURE = ssl._create_unverified_context()


def get(url: str, raw: bool = False):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60, context=INSECURE) as r:
                body = r.read()
            time.sleep(1.0)
            return body if raw else json.loads(body)
        except Exception as e:  # noqa: BLE001 - network: retry, then give up on this one
            print("retry", attempt, url[:120], e)
            time.sleep(10 * (attempt + 1))
    return None


def list_items(langs: set[str], cache: Path) -> dict[str, list[dict]]:
    if not cache.exists():
        with cache.open("w", encoding="utf-8") as fh:
            page, last = 1, 1
            while page <= last:
                d = get(f"{API}/transcriptions?CurrentVersion=1&limit=1000&page={page}")
                last = d["meta"]["lastPage"]
                for t in d["data"]:
                    codes = [lang["Code"] for lang in t.get("Language") or []]
                    if len(codes) == 1 and not t.get("NoText"):
                        fh.write(
                            json.dumps(
                                {"item": t["ItemId"], "lang": codes[0], "text": t["TextNoTags"]}
                            )
                            + "\n"
                        )
                page += 1
    by_lang: dict[str, list[dict]] = {}
    for line in cache.open(encoding="utf-8"):
        t = json.loads(line)
        if t["lang"] in langs:
            by_lang.setdefault(t["lang"], []).append(t)
    return by_lang


def story_is_modern(story: int, cache: dict[int, bool]) -> bool:
    """Stories from the Europeana 1914-1918 and 1989 collections are 20th century."""
    if story not in cache:
        d = get(f"{API}/stories/{story}")
        rec = (d or {}).get("data")
        rec = rec[0] if isinstance(rec, list) and rec else rec or {}
        ids = f"{rec.get('RecordId')} {rec.get('ExternalRecordId')} {rec.get('ImportName')}"
        cache[story] = "/2020601/" in ids or "1989" in ids
    return cache[story]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--langs", nargs="*", default=LANGS)
    ap.add_argument("--per-lang", type=int, default=1500)
    ap.add_argument("--per-story", type=int, default=40)
    a = ap.parse_args()
    story_cache: dict[int, bool] = {}
    by_lang = list_items(set(a.langs), RAW / "tb_transcriptions.jsonl")
    for lang in a.langs:
        items = by_lang.get(lang, [])
        random.Random(0).shuffle(items)
        out = RAW / f"tb_{lang}"
        (out / "pages").mkdir(parents=True, exist_ok=True)
        index = out / "pages.jsonl"
        done = (
            {json.loads(x)["item"] for x in index.open(encoding="utf-8")}
            if index.exists()
            else set()
        )
        seen = (
            {json.loads(x)["item"] for x in (out / "skipped.jsonl").open()}
            if (out / "skipped.jsonl").exists()
            else set()
        )
        stories: dict[int, int] = {}
        for x in index.open(encoding="utf-8") if index.exists() else []:
            s = json.loads(x)["story"]
            stories[s] = stories.get(s, 0) + 1
        print(lang, len(items), "transcriptions,", len(done), "pages already", flush=True)
        for t in items:
            if len(done) >= a.per_lang:
                break
            if t["item"] in done or t["item"] in seen:
                continue
            d = get(f"{API}/items/{t['item']}")
            rec = (d or {}).get("data")
            rec = rec[0] if isinstance(rec, list) and rec else rec
            ok = isinstance(rec, dict)
            year = int(rec["DateStart"][:4]) if ok and rec.get("DateStart") else 0
            cats = [
                p.get("Value")
                for p in (rec or {}).get("Properties") or []
                if p.get("PropertyTypeName") == "Category"
            ]
            hand = ok and (not cats or "Handwritten" in cats)
            story = rec.get("StoryId") if ok else None
            if ok and not year:
                year = 1914 if story_is_modern(story, story_cache) else 0
            if not (hand and year >= 1900 and stories.get(story, 0) < a.per_story):
                with (out / "skipped.jsonl").open("a") as fh:
                    fh.write(json.dumps({"item": t["item"]}) + "\n")
                continue
            try:
                link = json.loads(rec["ImageLink"])["@id"]
            except (TypeError, ValueError, KeyError):
                continue
            img = get(link if link.startswith("http") else "https://" + link, raw=True)
            if not img:
                continue
            path = f"pages/{story}_{t['item']}.jpg"
            (out / path).write_bytes(img)
            with index.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "item": t["item"],
                            "story": story,
                            "year": year,
                            "path": path,
                            "text": t["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            done.add(t["item"])
            stories[story] = stories.get(story, 0) + 1
            if len(done) % 50 == 0:
                print(lang, len(done), flush=True)
        print(lang, "done", len(done), flush=True)


if __name__ == "__main__":
    main()
