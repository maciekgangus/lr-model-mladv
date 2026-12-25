"""Unpack downloaded handwriting sets into the raw store and write their row files.

Each set arrives in ``data/raw/<source>/``. This keeps only the handwritten
lines or words, writes them as image files next to the download, writes
``data/processed/rows/<source>.jsonl`` (read by ``lr_model.data.lines`` through
``EXTRA_ROW_FILES``) and adds the set to ``data/raw/REGISTRY.md``. Lines of one
page, or words of one writer, share a ``parent_id``, so the line splits keep
them in one split.

    python scripts/add_line_sets.py            # every set below
    python scripts/add_line_sets.py aida_fi
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

from lr_model.data.build_manifest import PROCESSED_DIR, REPO_ROOT, ROWS_DIR

RAW = REPO_ROOT / "data" / "raw"


def _unzip(folder: Path, archive: str, members: list[dict]) -> None:
    with zipfile.ZipFile(folder / archive) as z:
        for r in members:
            if not (folder / r["path"]).exists():
                z.extract(r["path"], folder)


def aida_fi(folder: Path) -> list[dict]:
    """Finnish National Archives: handwritten letters and documents, 1900s.

    Only the ``*_handwritten_best`` and ``*_handwritten_semi`` annotation files;
    the typewritten, synthetic and ship-register lists are skipped.
    """
    rows = []
    with zipfile.ZipFile(folder / "final_rec_data.zip") as z:
        for name in z.namelist():
            if not re.search(r"annotations/\w+_handwritten_(best|semi)\.txt$", name):
                continue
            for line in z.read(name).decode("utf-8").splitlines():
                file, _, text = line.partition("\t")
                if file:
                    page = re.sub(r"_\d+\.jpg$", "", file)
                    rows.append(
                        {"path": f"final_rec_data/line_images/{file}", "text": text, "page": page}
                    )
    _unzip(folder, "final_rec_data.zip", rows)
    return rows


def haczech_cs(folder: Path) -> list[dict]:
    """Two Prague chronicles, 1913-1944; white ink on black, inverted when cleaned."""
    texts, rows = {}, []
    with zipfile.ZipFile(folder / "haczech.zip") as z:
        for name in z.namelist():
            if name.endswith("transliterations.json"):
                ms = name.split("/")[1]
                texts.update({f"{ms}/{k}": v for k, v in json.loads(z.read(name)).items()})
        for name in z.namelist():
            m = re.match(r"haczech/(\w+)/lines/((\d+)-\d+)\.png$", name)
            if m:
                ms, line, page = m.groups()
                rows.append(
                    {"path": name, "text": texts.get(f"{ms}/{line}"), "page": f"{ms}-{page}"}
                )
    _unzip(folder, "haczech.zip", rows)
    return rows


def lam_it(folder: Path) -> list[dict]:
    """Ludovico Antonio Muratori's manuscripts, 18th c.: one writer over 60 years.

    The parquet rows carry no page, so every 25 consecutive lines count as one.
    """
    import pyarrow.parquet as pq

    rows = []
    (folder / "lines").mkdir(exist_ok=True)
    for f in sorted(folder.glob("*.parquet")):
        t = pq.read_table(f, columns=["image", "text", "decade_id"]).to_pylist()
        for i, r in enumerate(t):
            path = f"lines/{f.stem}_{i:05d}.jpg"
            if not (folder / path).exists():
                (folder / path).write_bytes(r["image"]["bytes"])
            rows.append({"path": path, "text": r["text"], "page": f"{f.stem}_{i // 25}"})
    return rows


def _grid_cells(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Writing cells of a ruled form table: boxes between the ruling, taller than
    half of the tallest box (the thin label rows above them are dropped)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    h, w = g.shape
    hor = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 20, 1))
    )
    ver = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 20))
    )
    grid = cv2.dilate(hor | ver, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(255 - grid, connectivity=4)
    boxes = [
        tuple(stats[i, :4])
        for i in range(1, n)
        if w // 40 < stats[i, 2] < w // 2 and h // 60 < stats[i, 3] < h // 2
    ]
    if not boxes:
        return []
    tallest = max(b[3] for b in boxes)
    return [b for b in boxes if b[3] > tallest / 2]


def pl_forensic(folder: Path) -> list[dict]:
    """Forensic reference set, Greater Poland, 300 adults, 2020s (CC BY 4.0).

    Pages c-e of each questionnaire hold about 70 Polish words written in the
    writer's everyday hand, one per table cell; pages a-b (single letters and
    digits) are skipped. Each cell is cut inside its ruling; all words of one
    writer share a parent.
    """
    rows = []
    (folder / "words").mkdir(exist_ok=True)
    for archive in sorted(folder.glob("scans_*.zip")):
        with zipfile.ZipFile(archive) as z:
            for name in sorted(z.namelist()):
                m = re.match(r"(ID_\d+)/ID_\d+_([cde])\.jpg$", name)
                if not m:
                    continue
                writer, page = m.groups()
                img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
                for x, y, bw, bh in sorted(_grid_cells(img), key=lambda b: (b[1] // 50, b[0])):
                    pad = max(4, bh // 20)
                    cell = img[y + pad : y + bh - pad, x + pad : x + bw - pad]
                    if (
                        cell.size == 0
                        or (cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) < 128).mean() < 0.003
                    ):
                        continue  # empty cell
                    path = f"words/{writer}_{page}_{y:05d}_{x:05d}.jpg"
                    cv2.imwrite(str(folder / path), cell, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    rows.append({"path": path, "text": None, "page": writer})
    return rows


def cenatav_es(folder: Path) -> list[dict]:
    """CENATAV-HTR: Cuban Spanish forms, 187 writers, 2020s (no licence file).

    ``json/<form>.json`` gives the handwritten region and every line in the
    coordinates of the whole form; ``handwritten_text/<writer>/<form>.png`` is
    that region alone, so each line box is shifted by the region's corner. All
    lines of one writer share a parent.
    """
    db = folder / "HTR_CENATAV_DB"
    rows = []
    (folder / "lines").mkdir(exist_ok=True)
    for js in sorted((db / "json").glob("*.json")):
        form = js.stem
        writer = form.split("-")[0]
        ann = json.loads(js.read_text(encoding="utf-8"))[0]["annotations"]
        region = next((a["coordinates"] for a in ann if a["label"] == "handwritten_text"), None)
        img = cv2.imread(str(db / "handwritten_text" / writer / f"{form}.png"))
        if region is None or img is None:
            continue
        lines = [a for a in ann if a["label"] == "line"]
        for n, a in enumerate(lines):
            c = a["coordinates"]
            x, y = int(c["x"] - region["x"]), int(c["y"] - region["y"])
            crop = img[max(0, y) : y + int(c["height"]), max(0, x) : x + int(c["width"])]
            if crop.shape[0] < 10 or crop.shape[1] < 20:
                continue
            path = f"lines/{form}-{n:02d}.png"
            if not (folder / path).exists():
                cv2.imwrite(str(folder / path), crop)
            rows.append({"path": path, "text": a["extra_label"].replace("|", " "), "page": writer})
    return rows


def starwiz_ko(folder: Path, total: int = 24000) -> list[dict]:
    """Korean handwritten words with writer ids in the file names (HF StarWiz,
    licence unknown, probably from AI Hub). The same number of words is taken
    from every writer, ``total`` in all; ``labels.pkl`` is never unpickled."""
    with zipfile.ZipFile(folder / "Kor_Handwrite_Dataset_PROCESSED.zip") as z:
        by_writer: dict[str, list[str]] = {}
        for name in z.namelist():
            m = re.search(r"/(writer\d+)_\w+\.(?:jpg|png)$", name)
            if m:
                by_writer.setdefault(m.group(1), []).append(name)
    per = max(1, total // len(by_writer))
    rng = np.random.default_rng(0)
    rows = [
        {"path": name, "text": None, "page": writer}
        for writer, names in sorted(by_writer.items())
        for name in sorted(rng.choice(sorted(names), min(per, len(names)), replace=False))
    ]
    _unzip(folder, "Kor_Handwrite_Dataset_PROCESSED.zip", rows)
    return rows


def icdar13_el(folder: Path) -> list[dict]:
    """ICDAR 2013 writer-identification contest (NCSR Demokritos, 2012-13): every
    writer copied two English (``_1``, ``_2``) and two Greek (``_3``, ``_4``)
    paragraphs. Only the Greek ones are kept; lines are cut by the page detector.
    The archives are RAR, unpacked with 7-Zip (``7zz`` on PATH)."""
    import subprocess

    rows = []
    for archive in sorted(folder.glob("*.rar")):
        out = folder / "greek" / archive.stem
        if not out.exists():
            out.mkdir(parents=True)
            subprocess.run(
                ["7zz", "e", "-y", f"-o{out}", str(archive), "*_3.tif", "*_4.tif", "-r"],
                check=False,
                capture_output=True,
            )
        for tif in sorted(out.glob("*_[34].tif")):
            writer = tif.stem.split("_")[0]
            rows.append(
                {
                    "path": str(tif.relative_to(folder)),
                    "text": None,
                    "page": f"{archive.stem}_{writer}",
                }
            )
    return rows


def tohoku_ja(folder: Path, total: int = 30000) -> list[dict]:
    """Postwar Japanese student-movement leaflets, 1960s-70s (Tohoku University,
    CC0): ``transcriptions.csv`` gives every line's box, writing direction and a
    printed (活字) or handwritten (手書き) flag. Only handwritten lines are cut,
    at most ``total``, drawn from pages at random; only horizontal lines.
    Lines of one page share a parent."""
    import csv

    by_image: dict[str, list[dict]] = {}
    with (folder / "transcriptions.csv").open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            # horizontal lines only: turning a vertical line on its side would lay
            # every glyph sideways, a cue no other language has
            horizontal = r["writing_direction_canonical"] == "horizontal"
            if (
                r["printed_handwritten"] == "手書き"
                and horizontal
                and int(r["w"]) > 8
                and int(r["h"]) > 8
            ):
                by_image.setdefault(r["image_filename"], []).append(r)
    rng = np.random.default_rng(0)
    rows, keep = [], []
    for image in rng.permutation(sorted(by_image)):
        keep.append(image)
        if sum(len(by_image[i]) for i in keep) >= total:
            break
    (folder / "lines").mkdir(exist_ok=True)
    with zipfile.ZipFile(folder / "images.zip") as z:
        members = {Path(n).name: n for n in z.namelist()}
        for image in sorted(keep):
            name = members.get(image) or members.get(Path(image).with_suffix(".jpg").name)
            if name is None:
                continue
            img = None
            for r in by_image[image]:
                path = f"lines/{r['line_uid'].replace(':', '_')}.jpg"
                if not (folder / path).exists():
                    if img is None:
                        img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
                    x, y, w, h = (int(r[k]) for k in ("x", "y", "w", "h"))
                    crop = img[max(0, y) : y + h, max(0, x) : x + w]
                    if crop.size == 0:
                        continue
                    cv2.imwrite(str(folder / path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({"path": path, "text": r["transcription"], "page": Path(image).stem})
    return rows


def firemaker_nl(folder: Path) -> list[dict]:
    """Firemaker (NICI, 1999): 250 Dutch writers on 300 dpi forms. Page 1 is a
    copied text, page 4 a free description of a cartoon; the upper-case and
    forged pages are skipped. The printed header and footer are cut off (the
    band from 19% to 90% of the height is kept) and the page detector finds
    the lines."""
    import tarfile

    rows = []
    (folder / "pages").mkdir(exist_ok=True)
    with tarfile.open(folder / "firemaker.tgz") as tar:
        for m in tar:
            if not re.search(r"/p[14]-[^/]+/\d+\.tif$", m.name):
                continue
            stem = Path(m.name).stem
            path = f"pages/{stem}.png"
            if not (folder / path).exists():
                img = cv2.imdecode(
                    np.frombuffer(tar.extractfile(m).read(), np.uint8), cv2.IMREAD_GRAYSCALE
                )
                h = img.shape[0]
                cv2.imwrite(str(folder / path), img[int(0.19 * h) : int(0.90 * h)])
            rows.append({"path": path, "text": None, "page": stem[:3]})
    return rows


def transcribathon(folder: Path) -> list[dict]:
    """Handwritten 20th-century pages from Europeana Transcribathon, saved by
    ``scripts/crawl_transcribathon.py``; the page detector cuts the lines. A
    story (usually one writer's letters or diary) is the parent."""
    own = STOPWORDS.get(folder.name.removeprefix("tb_"))
    rows = []
    for line in (folder / "pages.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        words = re.findall(r"\w+", (r.get("text") or "").lower())
        # a page tagged Danish is often an English letter: keep it only when its
        # transcription has more of the language's function words than English ones
        if own and sum(w in own for w in words) <= sum(w in STOPWORDS["en"] for w in words):
            continue
        if (folder / r["path"]).exists():
            rows.append({"path": r["path"], "text": None, "page": str(r["story"])})
    return rows


STOPWORDS = {
    "en": set("the and to of was in it is that for with my we you i have had".split()),
    "da": set(
        "og det jeg til at er en af på som med har ikke den for de vi du han hun var blev".split()
    ),
    "it": set("di e il la che non per un una mi ti sono".split()),
}


SETS = {
    "aida_fi": dict(
        language="fi",
        url="https://huggingface.co/datasets/Kansallisarkisto/AIDA_ocr_training_data",
        license="mit",
        pick=aida_fi,
    ),
    "haczech_cs": dict(
        language="cs",
        url="http://hdl.handle.net/11234/1-3739",
        license="cc-by-nc-sa-4.0",
        pick=haczech_cs,
    ),
    "lam_it": dict(
        language="it",
        url="https://huggingface.co/datasets/ianua/LAM-handwritten",
        license="see dataset card (Kaggle original)",
        pick=lam_it,
    ),
    "cenatav_es": dict(
        language="es",
        url="https://github.com/ecarballea/CENATAV-HTR",
        license="none stated",
        pick=cenatav_es,
    ),
    "starwiz_ko": dict(
        language="ko",
        url="https://huggingface.co/datasets/StarWiz/Kor_Handwrite",
        license="unknown",
        pick=starwiz_ko,
    ),
    "icdar13_el": dict(
        language="el",
        url="https://users.iit.demokritos.gr/~louloud/ICDAR2013WriterIdentificationComp/ (Wayback)",
        license="none stated",
        pick=icdar13_el,
    ),
    "tohoku_ja": dict(
        language="ja",
        url="https://zenodo.org/records/25528414",
        license="cc0-1.0 (leaflet authors keep their rights)",
        pick=tohoku_ja,
    ),
    "firemaker_nl": dict(
        language="nl",
        url="https://zenodo.org/records/1194612",
        license="cc-by-4.0 (README: research use only)",
        pick=firemaker_nl,
    ),
    **{
        f"tb_{lang}": dict(
            language=lang,
            url="https://europeana.transcribathon.eu",
            license="per story, mostly CC BY-SA",
            pick=transcribathon,
        )
        for lang in ("it", "da", "et", "sv", "el", "nl", "sk", "ro", "lt", "bg", "hu", "tr")
    },
    "pl_forensic": dict(
        language="pl",
        url="https://zenodo.org/records/23070551",
        license="cc-by-4.0",
        pick=pl_forensic,
    ),
}


def add(source: str) -> int:
    spec = SETS[source]
    folder = RAW / source
    rows = spec["pick"](folder)
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    rel = Path("..") / "raw" / source  # relative to data/processed
    with (ROWS_DIR / f"{source}.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            row = {
                "id": f"{source}:{r['page']}:{Path(r['path']).stem}",
                "source": source,
                "language": spec["language"],
                "image": str(rel / r["path"]),
                "text": r["text"],
                "parent_id": f"{source}:{r['page']}",
                "boxes": None,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    assert rows and (PROCESSED_DIR / row["image"]).exists(), source
    registry = RAW / "REGISTRY.md"
    text = registry.read_text(encoding="utf-8") if registry.exists() else ""
    if f"| {source} |" not in text:
        size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e9
        with registry.open("a", encoding="utf-8") as fh:
            fh.write(
                f"| {source} | {spec['url']} | {spec['license']} | `data/raw/{source}` | "
                f"{size:.2f} GB | {len(rows)} | OK |  | handwritten only, scripts/add_line_sets.py |\n"
            )
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sources", nargs="*", help=f"default: all of {list(SETS)}")
    for source in ap.parse_args().sources or list(SETS):
        print(source, add(source), "rows")


if __name__ == "__main__":
    main()
