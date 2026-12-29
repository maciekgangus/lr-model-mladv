"""Convert visually verified Hugging Face handwriting datasets into ``data/lines_v2``.

Sources supported (all visually verified for horizontal real handwriting, zero
overlap with existing sources, language-content filtered):

* ``fr_belfort``: ``Teklia/Belfort-line`` (French archival cursive lines, ~25k+ rows)
* ``ru_school_notebooks``: ``ai-forever/school_notebooks_RU`` (Russian school notebooks,
  line crops from ``pupil_text`` polygons grouped by ``group_id``)
* ``en_bentham``: ``staghado/Bentham`` (English 18th-19th c. manuscript lines + official
  train/val/test partitions)

    uv run --with pyarrow --with opencv-python-headless --with numpy python scripts/add_extra_hf.py
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from lr_model.data.build_manifest import REPO_ROOT
from lr_model.data.lines import OUT_DIR, clean_crop
from lr_model.data.splits import has_language_content

RAW = REPO_ROOT / "data" / "raw"
MIN_LETTERS = 10


def _belfort_worker(args: tuple[str, bytes, str, str, str]) -> dict | None:
    stem, img_bytes, text, split, page = args
    if not has_language_content({"text": text}, min_letters=MIN_LETTERS):
        return None
    im = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    line = clean_crop(im)
    if line is None or line.shape[1] < 2 * line.shape[0]:
        return None
    rel = f"images/fr_belfort/{stem}.jpg"
    cv2.imwrite(str(OUT_DIR / rel), line, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {
        "id": f"fr_belfort:{stem}#0",
        "parent_id": f"fr_belfort:{page}",
        "source": "fr_belfort",
        "language": "fr",
        "split": split,
        "kind": "line",
        "image": rel,
        "text": text,
        "box": None,
        "width": line.shape[1],
        "height": line.shape[0],
    }


def build_fr_belfort(workers: int) -> list[dict]:
    import pyarrow.parquet as pq

    root = RAW / "fr_belfort" / "data"
    (OUT_DIR / "images" / "fr_belfort").mkdir(parents=True, exist_ok=True)
    jobs = []
    for fname, split in (("train.parquet", "train"), ("validation.parquet", "val"), ("test.parquet", "test")):
        pf = root / fname
        if not pf.exists():
            continue
        t = pq.read_table(pf, columns=["image", "text"])
        imgs = t["image"].to_pylist()
        txts = t["text"].to_pylist()
        for i, (v, txt) in enumerate(zip(imgs, txts)):
            b = v["bytes"] if isinstance(v, dict) else v
            jobs.append((f"{split}_{i:05d}", b, txt or "", split, f"{split}_p{i // 25}"))
    with Pool(workers) as pool:
        return [r for r in pool.imap(_belfort_worker, jobs, chunksize=32) if r]


def _ru_school_page_worker(args: tuple[str, str, bytes, list[tuple[int, str, list[list[float]]]]]) -> list[dict]:
    split, fname, img_bytes, groups = args
    im = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return []
    h_im, w_im = im.shape[:2]
    stem_base = Path(fname).stem
    out = []
    for gid, text, segs in groups:
        pts = np.concatenate([np.asarray(s, np.float32).reshape(-1, 2) for s in segs])
        x0, y0 = pts.min(0).astype(int)
        x1, y1 = pts.max(0).astype(int)
        hb, wb = y1 - y0, x1 - x0
        if wb < 2.5 * hb or hb < 18 or wb < 60:
            continue
        pad_y = max(2, int(0.08 * hb))
        pad_x = max(4, int(0.10 * hb))
        top = max(0, y0 - pad_y)
        crop = im[top : min(h_im, y1 + pad_y), max(0, x0 - pad_x) : min(w_im, x1 + pad_x)]
        line = clean_crop(crop, core=(y0 - top, y1 - top))
        if line is None or line.shape[1] < 2 * line.shape[0]:
            continue
        stem = f"{stem_base}_g{gid}"
        rel = f"images/ru_school_notebooks/{stem}.jpg"
        cv2.imwrite(str(OUT_DIR / rel), line, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out.append(
            {
                "id": f"ru_school_notebooks:{stem}#0",
                "parent_id": f"ru_school_notebooks:{stem_base}",
                "source": "ru_school_notebooks",
                "language": "ru",
                "split": split,
                "kind": "line",
                "image": rel,
                "text": text,
                "box": [int(x0), int(y0), int(x1), int(y1)],
                "width": line.shape[1],
                "height": line.shape[0],
            }
        )
    return out


def build_ru_school_notebooks(workers: int) -> list[dict]:
    root = RAW / "ru_school_notebooks"
    (OUT_DIR / "images" / "ru_school_notebooks").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(root / "images.zip")
    znames = {Path(n).name: n for n in z.namelist() if n.lower().endswith((".jpg", ".png"))}

    jobs = []
    for af, split in (
        ("annotations_train.json", "train"),
        ("annotations_val.json", "val"),
        ("annotations_test.json", "test"),
    ):
        p = root / af
        if not p.exists():
            continue
        ann = json.loads(p.read_text(encoding="utf-8"))
        img_by_id = {im["id"]: im["file_name"] for im in ann["images"]}
        by_img: dict[int, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for a in ann["annotations"]:
            if a["category_id"] == 0 and a.get("group_id") is not None and a.get("segmentation"):
                by_img[a["image_id"]][a["group_id"]].append(a)
        for iid, gmap in by_img.items():
            fname = img_by_id.get(iid)
            if not fname or fname not in znames:
                continue
            groups = []
            for gid, items in gmap.items():
                if len(items) < 2:
                    continue
                items_sorted = sorted(
                    items, key=lambda it: float(np.asarray(it["segmentation"][0][::2]).min())
                )
                txt = " ".join(
                    ((it.get("attributes") or {}).get("translation") or "").strip()
                    for it in items_sorted
                ).strip()
                if sum("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in txt) < MIN_LETTERS:
                    continue
                groups.append((gid, txt, [it["segmentation"][0] for it in items_sorted]))
            if groups:
                jobs.append((split, fname, z.read(znames[fname]), groups))

    rows: list[dict] = []
    with Pool(workers) as pool:
        for batch in pool.imap(_ru_school_page_worker, jobs, chunksize=4):
            rows.extend(batch)
    return rows


def _bentham_worker(args: tuple[str, str, str, str]) -> dict | None:
    png_path, txt_path, split, page = args
    text = Path(txt_path).read_text(encoding="utf-8", errors="ignore").strip() if Path(txt_path).exists() else ""
    if not has_language_content({"text": text}, min_letters=MIN_LETTERS):
        return None
    line = clean_crop(cv2.imread(png_path, cv2.IMREAD_COLOR))
    if line is None or line.shape[1] < 2 * line.shape[0]:
        return None
    stem = Path(png_path).stem
    rel = f"images/en_bentham/{stem}.jpg"
    cv2.imwrite(str(OUT_DIR / rel), line, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {
        "id": f"en_bentham:{stem}#0",
        "parent_id": f"en_bentham:{page}",
        "source": "en_bentham",
        "language": "en",
        "split": split,
        "kind": "line",
        "image": rel,
        "text": text,
        "box": None,
        "width": line.shape[1],
        "height": line.shape[0],
    }


def build_en_bentham(workers: int) -> list[dict]:
    root = RAW / "en_bentham" / "BenthamDatasetR0-GT"
    (OUT_DIR / "images" / "en_bentham").mkdir(parents=True, exist_ok=True)
    split_of_page: dict[str, str] = {}
    part_dir = root / "Partitions"
    for fname, split in (("Train.lst", "train"), ("Validation.lst", "val"), ("Test.lst", "test")):
        pf = part_dir / fname
        if pf.exists():
            for line in pf.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    split_of_page[line] = split
    jobs = []
    for png in sorted((root / "Images" / "Lines").glob("*.png")):
        stem = png.stem
        page = "_".join(stem.split("_")[:3])
        split = split_of_page.get(page, "unassigned")
        txt = root / "Transcriptions" / f"{stem}.txt"
        jobs.append((str(png), str(txt), split, page))
    with Pool(workers) as pool:
        return [r for r in pool.imap(_bentham_worker, jobs, chunksize=32) if r]


BUILDERS = {
    "fr_belfort": build_fr_belfort,
    "ru_school_notebooks": build_ru_school_notebooks,
    "en_bentham": build_en_bentham,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*", default=None, choices=list(BUILDERS))
    args = ap.parse_args(argv)
    todo = args.only or list(BUILDERS)
    for name in todo:
        rows = BUILDERS[name](args.workers)
        out = OUT_DIR / "rows" / f"{name}.jsonl"
        tmp = out.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.rename(out)
        print(json.dumps({"source": name, "rows": len(rows)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
