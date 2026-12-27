"""Clean fi (aida_fi) & et (et_lines) and replace untranscribed pt_hist_pages
with ALTO-XML-segmented, fully transcribed ``pt_hist_lines`` from
``SSamDav/portuguese-handwriting-16th-19th``.

Run on the GPU box:
    PYTHONPATH=src /bakha/vhome/mlesniak/lr-model/.venv/bin/python scripts/fix_pt_et_fi.py
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from lr_model.data.build_manifest import REPO_ROOT
from lr_model.data.lines import OUT_DIR, clean_crop
from lr_model.data.splits import has_language_content

RAW = REPO_ROOT / "data" / "raw" / "pt_hist_lines"

SW_WORDS = {
    "och",
    "som",
    "att",
    "den",
    "det",
    "med",
    "för",
    "till",
    "har",
    "var",
    "inte",
    "från",
    "eller",
    "på",
    "av",
    "är",
    "kan",
    "vid",
    "efter",
}
DE_WORDS = {
    "der",
    "die",
    "das",
    "und",
    "ist",
    "von",
    "mit",
    "für",
    "ein",
    "eine",
    "nicht",
    "auch",
    "den",
    "dem",
    "des",
    "auf",
    "zu",
    "ich",
    "sind",
}
EN_WORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "this",
    "from",
    "have",
    "are",
    "was",
    "were",
    "not",
    "will",
    "would",
}
DATE_STAMP_RE = re.compile(r"^\s*\d{1,2}[\.\-/]\s*[A-Za-zäöüõšž]+\.?\s*\d{2,4}\s*$")
CYR_RE = re.compile(r"[а-яА-ЯёЁ]")


def _is_foreign(text: str, stop_sets: tuple[set[str], ...]) -> bool:
    if CYR_RE.search(text):
        return True
    toks = set(re.findall(r"[a-zäöåõüšž]+", text.lower()))
    return any(len(toks & sw) >= 2 for sw in stop_sets)


def clean_rows_file(name: str, stop_sets: tuple[set[str], ...], min_letters: int = 6) -> None:
    path = OUT_DIR / "rows" / f"{name}.jsonl"
    bak = OUT_DIR / "rows" / f"{name}.jsonl.bak"
    if not bak.exists():
        shutil.copy2(path, bak)
    rows = [json.loads(line) for line in bak.open(encoding="utf-8")]
    kept = []
    dropped_short = dropped_foreign = dropped_stamp = 0
    for r in rows:
        txt = (r.get("text") or "").strip()
        if DATE_STAMP_RE.match(txt):
            dropped_stamp += 1
            continue
        if not has_language_content({"text": txt}, min_letters=min_letters):
            dropped_short += 1
            continue
        if _is_foreign(txt, stop_sets):
            dropped_foreign += 1
            continue
        kept.append(r)
    with path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"[{name}] {len(rows)} -> {len(kept)} "
        f"(dropped: short={dropped_short}, foreign={dropped_foreign}, stamp={dropped_stamp})",
        flush=True,
    )


def _extract_alto_lines(alto_xml: str) -> list[tuple[int, int, int, int, str]]:
    """Parse (x, y, w, h, text) from an ALTO v4 XML string."""
    try:
        root = ET.fromstring(alto_xml)
    except ET.ParseError:
        return []
    out = []
    for elem in root.iter():
        if not elem.tag.endswith("TextLine"):
            continue
        try:
            x = int(float(elem.attrib["HPOS"]))
            y = int(float(elem.attrib["VPOS"]))
            w = int(float(elem.attrib["WIDTH"]))
            h = int(float(elem.attrib["HEIGHT"]))
        except (KeyError, ValueError):
            continue
        words = [
            s.attrib.get("CONTENT", "").strip()
            for s in elem.iter()
            if s.tag.endswith("String") and s.attrib.get("CONTENT", "").strip()
        ]
        txt = " ".join(words).strip()
        if w > 0 and h > 0 and txt:
            out.append((x, y, w, h, txt))
    return out


def _pt_page_worker(args: tuple[str, str, bytes, str]) -> list[dict]:
    split, fname, img_bytes, alto_xml = args
    im = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return []
    h_im, w_im = im.shape[:2]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(fname).stem)
    out = []
    for idx, (x, y, w, h, text) in enumerate(_extract_alto_lines(alto_xml)):
        if not has_language_content({"text": text}, min_letters=10):
            continue
        pad_y = max(2, int(0.08 * h))
        pad_x = max(2, int(0.02 * w))
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(w_im, x + w + pad_x), min(h_im, y + h + pad_y)
        if x1 - x0 < 2 * max(1, y1 - y0):
            continue
        line = clean_crop(im[y0:y1, x0:x1])
        if line is None or line.shape[1] < 2.2 * line.shape[0]:
            continue
        rel = f"images/pt_hist_lines/{stem}_{idx:03d}.jpg"
        cv2.imwrite(str(OUT_DIR / rel), line, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out.append(
            {
                "id": f"pt_hist_lines:{stem}#{idx}",
                "parent_id": f"pt_hist_lines:{stem}",
                "source": "pt_hist_lines",
                "language": "pt",
                "split": split,
                "kind": "line",
                "image": rel,
                "text": text,
                "box": None,
                "width": line.shape[1],
                "height": line.shape[0],
            }
        )
    return out


def build_pt_hist_lines(workers: int, max_train_pages: int = 1800) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    RAW.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="SSamDav/portuguese-handwriting-16th-19th",
        repo_type="dataset",
        local_dir=str(RAW),
        allow_patterns=["data/*.parquet"],
    )
    (OUT_DIR / "images" / "pt_hist_lines").mkdir(parents=True, exist_ok=True)
    pqs = sorted((RAW / "data").glob("*.parquet"))
    jobs: list[tuple[str, str, bytes, str]] = []
    train_pages = 0
    for pf in pqs:
        split = "val" if "val" in pf.name else "train"
        t = pq.read_table(pf, columns=["image", "alto", "filename"])
        for img_v, alto, fname in zip(
            t["image"].to_pylist(), t["alto"].to_pylist(), t["filename"].to_pylist()
        ):
            if split == "train":
                if train_pages >= max_train_pages:
                    continue
                train_pages += 1
            b = img_v["bytes"] if isinstance(img_v, dict) else img_v
            if b and alto:
                jobs.append((split, fname or f"{split}_{len(jobs)}", b, alto))
    print(f"[pt_hist_lines] processing {len(jobs)} pages with {workers} workers...", flush=True)
    rows: list[dict] = []
    with Pool(workers) as pool:
        for page_rows in pool.imap(_pt_page_worker, jobs, chunksize=8):
            rows.extend(page_rows)
    out_path = OUT_DIR / "rows" / "pt_hist_lines.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[pt_hist_lines] wrote {len(rows)} clean transcribed lines -> {out_path}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-pt", action="store_true")
    a = ap.parse_args()
    clean_rows_file("aida_fi", (SW_WORDS, DE_WORDS, EN_WORDS), min_letters=6)
    clean_rows_file("et_lines", (SW_WORDS, DE_WORDS, EN_WORDS), min_letters=6)
    if not a.skip_pt:
        build_pt_hist_lines(a.workers)


if __name__ == "__main__":
    main()
