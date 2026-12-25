"""Download Google Fonts (OFL) for the synthetic line generator, many per script.

For each script, families that support it are taken in this order:
Handwriting, then Display, then the rest, each by popularity, up to ``--per``
(``--per-latin`` for Latin). The full TTF (the CSS API serves only a Latin subset)
comes from the google/fonts GitHub repository. Writes ``<out>/<Family>.ttf``, ``fonts.json`` (file -> scripts, the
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
TREE = "https://api.github.com/repos/google/fonts/git/trees/main?recursive=1"
ORDER = {"Handwriting": 0, "Display": 1}
# not text-like: codes, icons, pixel, hollow, glitch and 3D novelty faces
SKIP = re.compile(
    r"Code|Mono|Barcode|Icons|Symbols|Emoji|Flip|Wavefont|Redacted|Blank|Hollow|Glitch|Bubbles"
    r"|Iso$|Puddles|Gemstones|Shadow|Pixel|Tiny5|Press Start|Handjet|Jaini|Wet Paint|Dirt|Outline"
    r"|Inline|Stencil|Sixtyfour|Bitcount|Moirai|Bungee|Tektur|Silkscreen|Workbench|Nabla",
    re.I,
)
# OFL handwriting-style faces outside Google Fonts: file -> (url, scripts)
EXTRA = {
    "LXGWWenKai.ttf": (
        "https://github.com/lxgw/LxgwWenKai/releases/download/v1.530/LXGWWenKai-Regular.ttf",
        ["han", "japanese", "latin", "cyrillic", "greek"],
    ),
}


def fetch(url: str, ua: str = "Mozilla/4.0") -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def ttf_url(family: str, tree: dict[str, list[str]]) -> str | None:
    """The regular (or variable) TTF of ``family`` in the google/fonts tree."""
    files = tree.get(re.sub(r"\W", "", family).lower(), [])
    for pick in ("-Regular.ttf", "].ttf", ".ttf"):
        hits = [p for p in files if p.endswith(pick) and "Italic" not in p]
        if hits:
            return "https://raw.githubusercontent.com/google/fonts/main/" + urllib.parse.quote(
                min(hits, key=len)
            )
    return None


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
    tree: dict[str, list[str]] = {}
    for item in json.loads(fetch(TREE, "lr-model"))["tree"]:
        parts = item["path"].split("/")
        if len(parts) == 3 and parts[0] in ("ofl", "apache", "ufl") and parts[2].endswith(".ttf"):
            tree.setdefault(parts[1], []).append(item["path"])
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
                url = ttf_url(f["family"], tree)
                if url is None:
                    print("skip", f["family"])
                    continue
                (out / name).write_bytes(fetch(url))
                time.sleep(0.2)
            subs = [s for s, g in SCRIPTS.items() if g in f["subsets"]]
            prev = scripts.get(name, [])
            scripts[name] = [script] + [s for s in prev + subs if s != script] if not prev else prev
            if "latin-ext" in f["subsets"] or "latin" in f["subsets"]:
                scripts[name] += [] if "latin" in scripts[name] else ["latin"]
            meta[name] = {"family": f["family"], "category": f["category"]}
        print(script, sum(1 for v in scripts.values() if script in v), flush=True)
    for name, (url, subs) in EXTRA.items():
        if not (out / name).exists():
            (out / name).write_bytes(fetch(url, "lr-model"))
        scripts[name] = subs
        meta[name] = {"family": name[:-4], "category": "Handwriting"}
    for f in out.glob("*.ttf"):  # faces dropped by SKIP since an earlier run
        if f.name not in scripts:
            f.unlink()
    (out / "fonts.json").write_text(json.dumps(scripts, indent=1, ensure_ascii=False))
    (out / "fonts_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
