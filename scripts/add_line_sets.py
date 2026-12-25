"""Unpack downloaded line datasets into the raw store and write their row files.

Each set arrives as one archive in ``data/raw/<source>/``. This keeps only the
handwritten line images, unpacks them next to the archive, writes
``data/processed/rows/<source>.jsonl`` (read by ``lr_model.data.lines`` through
``EXTRA_ROW_FILES``) and adds the set to ``data/raw/REGISTRY.md``. Lines of one
page share a ``parent_id``, so the line splits keep a page in one split.

    python scripts/add_line_sets.py            # every set below
    python scripts/add_line_sets.py aida_fi
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

from lr_model.data.build_manifest import PROCESSED_DIR, REPO_ROOT, ROWS_DIR

RAW = REPO_ROOT / "data" / "raw"


def aida_fi(z: zipfile.ZipFile) -> list[dict]:
    """Finnish National Archives: handwritten letters and documents, 1900s.

    Only the ``*_handwritten_best`` and ``*_handwritten_semi`` annotation files;
    the typewritten, synthetic and ship-register lists are skipped.
    """
    rows = []
    for name in z.namelist():
        if not re.search(r"annotations/\w+_handwritten_(best|semi)\.txt$", name):
            continue
        for line in z.read(name).decode("utf-8").splitlines():
            file, _, text = line.partition("\t")
            if file:
                page = re.sub(r"_\d+\.jpg$", "", file)
                rows.append(
                    {"member": f"final_rec_data/line_images/{file}", "text": text, "page": page}
                )
    return rows


def haczech_cs(z: zipfile.ZipFile) -> list[dict]:
    """Two Prague chronicles, 1913-1944; white ink on black, inverted when cleaned."""
    texts = {}
    for name in z.namelist():
        if name.endswith("transliterations.json"):
            ms = name.split("/")[1]
            texts.update({f"{ms}/{k}": v for k, v in json.loads(z.read(name)).items()})
    rows = []
    for name in z.namelist():
        m = re.match(r"haczech/(\w+)/lines/((\d+)-\d+)\.png$", name)
        if m:
            ms, line, page = m.groups()
            rows.append({"member": name, "text": texts.get(f"{ms}/{line}"), "page": f"{ms}-{page}"})
    return rows


SETS = {
    "aida_fi": dict(
        language="fi",
        archive="final_rec_data.zip",
        url="https://huggingface.co/datasets/Kansallisarkisto/AIDA_ocr_training_data",
        license="mit",
        pick=aida_fi,
    ),
    "haczech_cs": dict(
        language="cs",
        archive="haczech.zip",
        url="http://hdl.handle.net/11234/1-3739",
        license="cc-by-nc-sa-4.0",
        pick=haczech_cs,
    ),
}


def add(source: str) -> int:
    spec = SETS[source]
    folder = RAW / source
    with zipfile.ZipFile(folder / spec["archive"]) as z:
        rows = spec["pick"](z)
        for r in rows:
            if not (folder / r["member"]).exists():
                z.extract(r["member"], folder)
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    rel = Path("..") / "raw" / source  # relative to data/processed
    with (ROWS_DIR / f"{source}.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            row = {
                "id": f"{source}:{r['page']}:{Path(r['member']).stem}",
                "source": source,
                "language": spec["language"],
                "image": str(rel / r["member"]),
                "text": r["text"],
                "parent_id": f"{source}:{r['page']}",
                "boxes": None,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    registry = RAW / "REGISTRY.md"
    line = (
        f"| {source} | {spec['url']} | {spec['license']} | `data/raw/{source}` | "
        f"{sum(f.stat().st_size for f in folder.rglob('*') if f.is_file()) / 1e9:.2f} GB | "
        f"{len(rows)} | OK |  | handwritten lines only, added by scripts/add_line_sets.py |\n"
    )
    text = registry.read_text(encoding="utf-8") if registry.exists() else ""
    if f"| {source} |" not in text:
        with registry.open("a", encoding="utf-8") as fh:
            fh.write(line)
    assert (PROCESSED_DIR / row["image"]).exists(), row["image"]
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sources", nargs="*", help=f"default: all of {list(SETS)}")
    for source in ap.parse_args().sources or list(SETS):
        print(source, add(source), "lines")


if __name__ == "__main__":
    main()
