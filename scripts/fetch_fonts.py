"""Download Google Fonts (OFL) for the synthetic line generator, many per script.

For each script, families that support it are taken in this order:
Handwriting, then Display, then the rest, each by popularity, up to ``--per``
(``--per-latin`` for Latin). The regular weight comes as TTF through the CSS
API. Writes ``<out>/<Family>.ttf``, ``fonts.json`` (file -> scripts, the
target script first, read by ``lr_model.augment.render.FontPool``) and
``fonts_meta.json`` (file -> family, category) for the report.

    python scripts/fetch_fonts.py --out data/fonts_v2
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

# FontPool script name -> Google Fonts subset
SCRIPTS = {
    "latin": "latin-ext",
    "vietnamese": "vietnamese",
    "cyrillic": "cyrillic",
    "greek": "greek",
    "hebrew": "hebrew",
    "arabic": "arabic",
    "devanagari": "devanagari",
    "thai": "thai",
    "han": "chinese-simplified",
    "japanese": "japanese",
    "hangul": "korean",
}
ORDER = {"Handwriting": 0, "Display": 1}
SKIP = re.compile(r"Code|Mono|Barcode|Icons|Symbols|Emoji|Flip|Wavefont|Redacted|Blank", re.I)


def fetch(url: str, ua: str = "Mozilla/4.0") -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/fonts_v2")
    ap.add_argument("--per", type=int, default=15)
    ap.add_argument("--per-latin", type=int, default=40)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_raw = fetch("https://fonts.google.com/metadata/fonts").decode()
    fams = json.loads(meta_raw[meta_raw.index("{") :])["familyMetadataList"]
    fams = [f for f in fams if not SKIP.search(f["family"])]
    scripts: dict[str, list[str]] = {}
    meta: dict[str, dict] = {}
    for script, subset in SCRIPTS.items():
        cands = sorted(
            (f for f in fams if subset in f["subsets"]),
            key=lambda f: (ORDER.get(f["category"], 2), f.get("popularity", 9999)),
        )
        for f in cands[: a.per_latin if script == "latin" else a.per]:
            name = re.sub(r"\W", "", f["family"]) + ".ttf"
            if not (out / name).exists():
                try:
                    css = fetch(
                        "https://fonts.googleapis.com/css?family=" + urllib.parse.quote(f["family"])
                    ).decode()
                    (out / name).write_bytes(fetch(re.search(r"url\((\S+?\.ttf)\)", css).group(1)))
                    time.sleep(0.3)
                except Exception as e:  # noqa: BLE001 - a missing family is skipped
                    print("skip", f["family"], e)
                    continue
            subs = [s for s, g in SCRIPTS.items() if g in f["subsets"]]
            prev = scripts.get(name, [])
            scripts[name] = [script] + [s for s in prev + subs if s != script] if not prev else prev
            if "latin-ext" in f["subsets"] or "latin" in f["subsets"]:
                scripts[name] += [] if "latin" in scripts[name] else ["latin"]
            meta[name] = {"family": f["family"], "category": f["category"]}
        print(script, sum(1 for v in scripts.values() if script in v), flush=True)
    (out / "fonts.json").write_text(json.dumps(scripts, indent=1, ensure_ascii=False))
    (out / "fonts_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
