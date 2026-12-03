#!/usr/bin/env python3
"""P0 training-corpus downloader for the LR model.

Idempotent + resumable. Run from the repo root:

    uv run --with huggingface_hub --with datasets python scripts/download_p0.py

What it does
------------
* HF hub sources: snapshot_download (with byte caps / allow_patterns) or
  ``datasets`` streaming with per-language row caps. Mega-sets
  (docatlas_instruct, Synthdog-Multilingual-100) are pulled as SUBSETS only.
* Direct zips via plain HTTP (ICDAR2015 mirror, HierText mirror, Total-Text,
  TextOCR) with resume + sha256.
* Gated repos are skipped unless HF_TOKEN/HUGGINGFACE_HUB_TOKEN is set and are
  recorded as GATED. RRC-registration sets are recorded as
  NEEDS-REGISTRATION / TODO with exact URLs (never blocking).

Output layout
-------------
* ``data/raw/<source>/...``            kept archives + state (``state.json``)
* ``data/raw/REGISTRY.md``             per-dataset registry (status, license, ...)
* ``data/processed/images/<source>/<lang>/...``   normalized images
* ``data/processed/rows/<source>.jsonl``          manifest rows (see build_manifest)

Manifest row schema (consumed by ``src/lr_model/data/build_manifest.py``)::

    {"id", "source", "language", "image", "text"?, "boxes"?, "width", "height"}

Re-running the script skips finished sources and resumes partial ones
(already-emitted row ids are never duplicated).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
IMAGES_DIR = PROCESSED_DIR / "images"
ROWS_DIR = PROCESSED_DIR / "rows"
STATE_PATH = RAW_DIR / "state.json"
REGISTRY_PATH = RAW_DIR / "REGISTRY.md"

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
# ISO 639-2/639-1 aliases seen in the wild -> our ISO 639-1 target codes
LANG_ALIASES = {
    # ISO 639-3 / B codes (e.g. CATMuS)
    "deu": "de",
    "ger": "de",
    "fra": "fr",
    "fre": "fr",
    "eng": "en",
    "ita": "it",
    "spa": "es",
    "por": "pt",
    "nld": "nl",
    "dut": "nl",
    "swe": "sv",
    "pol": "pl",
    "ces": "cs",
    "cze": "cs",
    "slk": "sk",
    "hun": "hu",
    "dan": "da",
    "ara": "ar",
    "heb": "he",
    "iw": "he",
    "in": "id",
    "ji": "yi",
    "jw": "jv",
    "mo": "ro",
    "sh": "sr",
    "cn": "zh",
    "ua": "uk",
    "cz": "cs",
    "gr": "el",
    "gk": "el",
    "pe": "fa",
}
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
HF_API = "https://huggingface.co/api/datasets"
DS_SERVER = "https://datasets-server.huggingface.co"

TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def norm_lang(code: str | None) -> str | None:
    if not code:
        return None
    code = code.strip().lower().replace("_", "-")
    code = LANG_ALIASES.get(code, code)
    return code if code in TARGET_SET else None


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #
def http_request(
    url: str,
    *,
    dest: Path | None = None,
    retries: int = 5,
    timeout: int = 60,
    headers: dict | None = None,
) -> urllib.response.addinfourl:
    """GET with browser UA + retry/backoff. Streams to ``dest`` when given."""
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
            if dest is None:
                return resp
            expected = resp.headers.get("Content-Length")
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as fh, resp:
                shutil_copy(resp, fh)
            got = tmp.stat().st_size
            if expected is not None and int(expected) != got:
                tmp.unlink(missing_ok=True)
                raise ConnectionError(f"truncated download {url}: {got}/{expected}")
            tmp.rename(dest)
            return resp
        except Exception as err:  # noqa: BLE001 - we want to retry everything
            last_err = err
            if isinstance(err, urllib.error.HTTPError) and err.code in (401, 403, 404):
                raise
            time.sleep(min(30, 2**attempt))
    raise last_err if last_err else RuntimeError(f"failed: {url}")


def shutil_copy(src, dst, chunk: int = 1 << 20) -> None:
    while True:
        buf = src.read(chunk)
        if not buf:
            break
        dst.write(buf)


def http_bytes(url: str, retries: int = 5, timeout: int = 120) -> bytes:
    with http_request(url, retries=retries, timeout=timeout) as resp:
        return resp.read()


def http_json(url: str, retries: int = 5, timeout: int = 60):
    return json.loads(http_bytes(url, retries=retries, timeout=timeout))


def hf_repo_info(repo_id: str) -> dict:
    return http_json(f"{HF_API}/{repo_id}")


def hf_tree(repo_id: str) -> list[dict]:
    """Full (paginated) file tree of a HF dataset repo."""
    files: list[dict] = []
    url = f"{HF_API}/{repo_id}/tree/main?recursive=true&limit=1000"
    while url:
        with http_request(url) as resp:
            files.extend(json.loads(resp.read()))
            link = resp.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return files


def ds_server(path: str, params: dict, retries: int = 8, timeout: int = 120):
    """Call the HF datasets-server API with backoff (index can be loading)."""
    qs = urllib.parse.urlencode(params)
    url = f"{DS_SERVER}/{path}?{qs}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            return http_json(url, retries=1, timeout=timeout)
        except Exception as err:  # noqa: BLE001
            last = err
            time.sleep(min(60, 5 * (attempt + 1)))
    raise last if last else RuntimeError(url)


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Context: state, budget, row emission
# --------------------------------------------------------------------------- #
class Ctx:
    def __init__(self, budget_gb: float, force: bool = False):
        self.budget_bytes = int(budget_gb * 1e9)
        self.force = force
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        ROWS_DIR.mkdir(parents=True, exist_ok=True)
        self.state = self._load_state()
        self._row_fh: dict[str, object] = {}
        self._existing_ids: dict[str, set[str]] = {}
        self._lang_counts: dict[str, dict[str, int]] = {}
        self.downloaded_now = 0
        self._usage_cache = -1
        self._usage_at = 0.0
        self._usage_ttl = 5.0

    # -- state ------------------------------------------------------------- #
    def _load_state(self) -> dict:
        if STATE_PATH.exists():
            try:
                return json.loads(STATE_PATH.read_text())
            except Exception:  # noqa: BLE001
                pass
        return {"sources": {}}

    def save_state(self) -> None:
        STATE_PATH.write_text(json.dumps(self.state, indent=2, ensure_ascii=False))

    def src(self, name: str) -> dict:
        return self.state["sources"].setdefault(
            name,
            {"status": "PENDING", "rows": 0, "bytes": 0, "langs": {}, "archives": {}, "notes": ""},
        )

    # -- budget ------------------------------------------------------------ #
    def disk_usage(self) -> int:
        # cached: rglob over 100k+ files on every row would be quadratic
        now = time.time()
        if self._usage_cache >= 0 and now - self._usage_at < self._usage_ttl:
            return self._usage_cache
        self.downloaded_now = 0  # fresh scan below sees everything written so far
        total = 0
        for base in (RAW_DIR, PROCESSED_DIR):
            for p in base.rglob("*"):
                if p.is_file():
                    try:
                        total += p.stat().st_size
                    except OSError:
                        pass
        self._usage_cache = total
        # stamp *after* the scan and keep it for 10x the scan time: on network
        # storage one scan takes longer than a fixed 5 s TTL, so every call rescanned
        self._usage_at = time.time()
        self._usage_ttl = max(5.0, 10 * (self._usage_at - now))
        return total

    def can_spend(self, n: int) -> bool:
        # disk_usage() already includes files fetched in this run; adding
        # downloaded_now as well double-counted them and exhausted the budget
        # at ~half of it. downloaded_now now only covers bytes written since the
        # last (cached, <=5 s old) scan — disk_usage() resets it on rescan.
        usage = self.disk_usage()
        return usage + self.downloaded_now + n < self.budget_bytes

    def add_bytes(self, n: int) -> None:
        self.downloaded_now += n

    # -- rows -------------------------------------------------------------- #
    def _rows_path(self, source: str) -> Path:
        return ROWS_DIR / f"{source}.jsonl"

    def _load_existing(self, source: str) -> None:
        path = self._rows_path(source)
        ids: set[str] = set()
        counts: dict[str, int] = {}
        stems: set[str] = set()
        if path.exists():
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:  # noqa: BLE001
                        continue
                    ids.add(row["id"])
                    counts[row["language"]] = counts.get(row["language"], 0) + 1
                    stem = Path(row["image"]).name.rsplit(".", 1)[0].rsplit("-", 1)[0]
                    stems.add(stem)
        self._existing_ids[source] = ids
        self._existing_stems = getattr(self, "_existing_stems", {})
        self._existing_stems[source] = stems
        self._lang_counts[source] = counts

    def lang_count(self, source: str, lang: str) -> int:
        return self._lang_counts.get(source, {}).get(lang, 0)

    def emit(self, source: str, row: dict) -> bool:
        """Append a manifest row; returns False if it already existed."""
        if source not in self._existing_ids:
            self._load_existing(source)
        rid = row["id"]
        if rid in self._existing_ids[source]:
            return False
        self._existing_ids[source].add(rid)
        lang = row["language"]
        counts = self._lang_counts[source]
        counts[lang] = counts.get(lang, 0) + 1
        if source not in self._row_fh:
            self._row_fh[source] = open(self._rows_path(source), "a", encoding="utf-8")
        self._row_fh[source].write(json.dumps(row, ensure_ascii=False) + "\n")
        self._row_fh[source].flush()
        return True

    def close(self) -> None:
        for fh in self._row_fh.values():
            fh.close()
        self._row_fh.clear()
        self.save_state()

    # -- images ------------------------------------------------------------ #
    def save_image(self, data: bytes, source: str, lang: str, stem: str):
        """Save raw image bytes; returns (relpath, width, height, ext)."""
        from PIL import Image

        ext = sniff_ext(data)
        digest = hashlib.sha1(data).hexdigest()[:16]
        rel = Path("images") / source / lang / f"{stem}-{digest}{ext}"
        path = PROCESSED_DIR / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(path)
        self.add_bytes(len(data))
        with Image.open(path) as img:
            w, h = img.size
        return str(rel), w, h, ext

    def save_pil(self, img, source: str, lang: str, stem: str, *, max_side_png: int = 1200):
        """Re-encode a PIL image (PNG for small/gray, JPEG otherwise)."""
        from PIL import Image  # noqa: F401

        buf = io.BytesIO()
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        if max(img.size) <= max_side_png and img.mode == "L":
            img.save(buf, format="PNG")
            ext = ".png"
        else:
            if img.mode == "L":
                img = img.convert("RGB")
            img.save(buf, format="JPEG", quality=90)
            ext = ".jpg"
        data = buf.getvalue()
        digest = hashlib.sha1(data).hexdigest()[:16]
        rel = Path("images") / source / lang / f"{stem}-{digest}{ext}"
        path = PROCESSED_DIR / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.add_bytes(len(data))
        w, h = img.size
        return str(rel), w, h, ext


def sniff_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:2] == b"BM":
        return ".bmp"
    return ".img"


def pil_from_value(v):
    """Extract a PIL image from a HF row value (Image feature)."""
    from PIL import Image

    if isinstance(v, Image.Image):
        return v
    if isinstance(v, dict):
        if v.get("bytes"):
            return Image.open(io.BytesIO(v["bytes"]))
        p = v.get("path")
        if p and not str(p).startswith("hf://") and os.path.exists(str(p)):
            return Image.open(str(p))
    if isinstance(v, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(v)))
    return None


def row_id(source: str, *parts) -> str:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]
    return f"{source}:{h}"


# --------------------------------------------------------------------------- #
# Source handlers
# --------------------------------------------------------------------------- #
def _parquet_files(repo: str, config: str | None, splits: list[str]) -> list[str]:
    """HF paths (openable via HfFileSystem) of parquet shards, in split order."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=TOKEN)
    cfg = config or "default"
    out: list[str] = []
    # 1) auto-converted parquet branch
    try:
        for split in splits:
            found = sorted(fs.glob(f"datasets/{repo}@refs/convert/parquet/{cfg}/{split}/*.parquet"))
            out.extend(found)
    except Exception:  # noqa: BLE001
        pass
    if out:
        return out
    # 2) in-repo parquet files on main
    try:
        tree = hf_tree(repo)
        pq_files = [
            f["path"] for f in tree if f.get("type") == "file" and f["path"].endswith(".parquet")
        ]

        def key(p: str):
            for i, s in enumerate(splits):
                if f"/{s}/" in p or p.startswith(f"{s}/") or p.startswith(f"data/{s}"):
                    return (i, p)
            return (len(splits), p)

        pq_files.sort(key=key)
        out = [f"datasets/{repo}@main/{p}" for p in pq_files]
    except Exception:  # noqa: BLE001
        pass
    return out


def handler_hf_stream(ctx: Ctx, spec: dict) -> None:
    """Fast row-capped reader for HF parquet datasets.

    Reads parquet shards row-group by row-group through HfFileSystem (range
    requests), so only the consumed prefix of each shard is downloaded.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    name = spec["name"]
    repo = spec["repo"]
    config = spec.get("config")
    splits = spec.get("splits", ["train"])
    default_lang = spec.get("language")
    cap = spec.get("cap", 5000)
    text_fields = spec.get("text_fields", ["text"])
    lang_field = spec.get("lang_field")
    label_field = spec.get("label_field")
    image_field = spec.get("image_field", "image")
    where = spec.get("where", {})  # field -> required value (row filter)
    box_fn = spec.get("box_fn")
    rec = ctx.src(name)
    try:
        info = hf_repo_info(repo)
    except Exception as err:  # noqa: BLE001
        rec.update(status="BLOCKED", notes=str(err)[:300])
        return
    if info.get("gated") and not TOKEN:
        rec.update(status="GATED", notes=f"gated={info.get('gated')}; set HF_TOKEN to download")
        return
    paths = _parquet_files(repo, config, splits)
    if not paths:
        rec.update(status="BLOCKED", notes="no parquet shards found")
        return
    fs = HfFileSystem(token=TOKEN)
    label_names = None
    total = 0
    for hf_path in paths:
        if total >= cap or not ctx.can_spend(64 << 20):
            break
        try:
            pf = pq.ParquetFile(fs.open(hf_path, "rb"))
        except Exception as err:  # noqa: BLE001
            rec.setdefault("notes", "")
            rec["notes"] += f" | {hf_path.rsplit('/', 1)[-1]}: {type(err).__name__}"
            continue
        if label_field and label_names is None:
            try:
                md = pf.schema_arrow.metadata or {}
                hfmd = json.loads(md.get(b"huggingface", b"{}"))
                for f in hfmd.get("features", []):
                    if f["name"] == label_field:
                        t = f.get("type", {})
                        if isinstance(t, dict):
                            label_names = t.get("names")
            except Exception:  # noqa: BLE001
                pass
        for rg in range(pf.num_row_groups):
            if total >= cap or not ctx.can_spend(64 << 20):
                break
            table = pf.read_row_group(rg)
            rows = table.to_pylist()
            for i, row in enumerate(rows):
                if total >= cap or not ctx.can_spend(1 << 20):
                    break
                if any(row.get(k) != v for k, v in where.items()):
                    continue
                lang = norm_lang(row.get(lang_field)) if lang_field else default_lang
                if lang is None:
                    continue
                if ctx.lang_count(name, lang) >= cap:
                    break
                text = None
                for tf in text_fields:
                    if row.get(tf):
                        text = str(row[tf])[:2000]
                        break
                if text and text.lstrip().startswith("<?xml"):  # ALTO/PAGE xml -> plain text
                    text = " ".join(re.findall(r'CONTENT="([^"]*)"', text))[:2000] or None
                if (
                    label_field
                    and text is None
                    and label_names is not None
                    and row.get(label_field) is not None
                ):
                    try:
                        text = label_names[int(row[label_field])]
                    except Exception:  # noqa: BLE001
                        pass
                img = pil_from_value(row.get(image_field))
                if img is None:
                    # image referenced by path (e.g. rukopys/samogita) -> fetch via resolve URL
                    v = row.get(image_field)
                    if isinstance(v, dict) and v.get("path"):
                        p = str(v["path"]).removeprefix("hf://")
                        m = re.match(r"datasets/(.+)@([^/]+)/(.+)", p)
                        urls = []
                        if m:
                            urls.append(
                                f"https://huggingface.co/datasets/{m.group(1)}/resolve/{m.group(2)}/{m.group(3)}"
                            )
                        urls.append(f"https://huggingface.co/datasets/{repo}/resolve/main/{p}")
                        for u in urls:
                            try:
                                img = pil_from_value(http_bytes(u))
                                if img is not None:
                                    break
                            except Exception:  # noqa: BLE001
                                continue
                if img is None:
                    continue
                stem = f"{hf_path.rsplit('/', 2)[-2]}-{rg}-{i}"
                try:
                    rel, w, h, _ = ctx.save_pil(img, name, lang, stem)
                except OSError:  # truncated / corrupt image bytes: skip the row
                    continue
                boxes = box_fn(row) if box_fn else None
                if boxes and len(boxes) > 1:
                    for j, (quad, btext) in enumerate(boxes):
                        ctx.emit(
                            name,
                            {
                                "id": row_id(name, rel, j),
                                "source": name,
                                "language": lang,
                                "image": rel,
                                "text": btext,
                                "boxes": [quad],
                                "width": w,
                                "height": h,
                            },
                        )
                        total += 1
                    continue
                ctx.emit(
                    name,
                    {
                        "id": row_id(name, rel),
                        "source": name,
                        "language": lang,
                        "image": rel,
                        "text": text,
                        "boxes": [boxes[0][0]] if boxes else None,
                        "width": w,
                        "height": h,
                    },
                )
                total += 1
    rec["rows"] = sum(ctx._lang_counts.get(name, {}).values())
    rec["langs"] = ctx._lang_counts.get(name, {})
    if rec["rows"] > 0:
        rec["status"] = "OK"
    elif rec.get("status") == "PENDING":
        rec["status"] = "OK"


def handler_hf_filter(ctx: Ctx, spec: dict) -> None:
    """Row-capped subset of a big single-config dataset via datasets-server /filter.

    Used for ahmedheakl/docatlas_instruct (~181k pages, 72 GB): we page the
    /filter endpoint per language and download only the selected page images.
    """
    name = spec["name"]
    repo = spec["repo"]
    config = spec.get("config", "default")
    split = spec.get("split", "train")
    lang_field = spec["lang_field"]
    cap = spec.get("cap", 3000)
    text_field = spec.get("text_field")
    rec = ctx.src(name)
    langs = spec.get("langs", TARGET_LANGS)
    page = 100
    ctx._load_existing(name)

    def one_lang(lang: str) -> None:
        if ctx.lang_count(name, lang) >= cap:
            return
        want = cap - ctx.lang_count(name, lang)
        offset = 0
        while want > 0:
            if not ctx.can_spend(50 << 20):
                rec.setdefault("notes", "")
                rec["notes"] += " | budget exhausted"
                break
            try:
                data = ds_server(
                    "filter",
                    {
                        "dataset": repo,
                        "config": config,
                        "split": split,
                        "where": f"\"{lang_field}\"='{lang}'",
                        "offset": offset,
                        "length": min(page, want),
                    },
                )
            except Exception as err:  # noqa: BLE001
                rec.update(status="BLOCKED", notes=f"datasets-server filter failed: {err}")
                return
            rows = data.get("rows", [])
            if not rows:
                break
            srcs = []
            stems = getattr(ctx, "_existing_stems", {}).get(name, set())
            for r in rows:
                rid = f"{name}:{lang}:{r['row_idx']}"
                if rid in ctx._existing_ids.get(name, set()):
                    continue  # already downloaded in a previous run
                if f"{lang}-{r['row_idx']}" in stems:
                    continue  # legacy content-hash id, same image stem
                if want <= 0:
                    break
                srcs.append((r["row_idx"], r["row"], rid))
                want -= 1
            if srcs:
                with cf.ThreadPoolExecutor(max_workers=8) as ex:
                    blobs = list(ex.map(lambda t: http_bytes(t[1]["image"]["src"]), srcs))
                for (rix, r, rid), blob in zip(srcs, blobs):
                    if not blob:
                        continue
                    text = r.get(text_field) if text_field else None
                    rel, w, h, _ = ctx.save_image(blob, name, lang, f"{lang}-{rix}")
                    ctx.emit(
                        name,
                        {
                            "id": rid,
                            "source": name,
                            "language": lang,
                            "image": rel,
                            "text": (str(text)[:2000] if text else None),
                            "boxes": None,
                            "width": w,
                            "height": h,
                        },
                    )
            offset += len(rows)
            if len(rows) < page:
                break

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(one_lang, langs))
    rec["rows"] = sum(ctx._lang_counts.get(name, {}).values())
    rec["langs"] = ctx._lang_counts.get(name, {})
    if rec["rows"] > 0:
        rec["status"] = "OK"
    elif rec.get("status") == "PENDING":
        rec["status"] = "OK"


def handler_snapshot(ctx: Ctx, spec: dict) -> None:
    """snapshot_download with allow_patterns / byte cap, then a local parser."""
    from huggingface_hub import snapshot_download

    name = spec["name"]
    repo = spec["repo"]
    rec = ctx.src(name)
    try:
        info = hf_repo_info(repo)
    except Exception as err:  # noqa: BLE001
        rec.update(status="BLOCKED", notes=str(err))
        return
    if info.get("gated") and not TOKEN:
        rec.update(status="GATED", notes=f"gated={info.get('gated')}; set HF_TOKEN to download")
        return
    try:
        files = [f for f in hf_tree(repo) if f.get("type") == "file"]
    except Exception as err:  # noqa: BLE001
        rec.update(status="BLOCKED", notes=f"tree failed: {err}")
        return
    patterns = spec.get("patterns")
    max_bytes = spec.get("max_bytes")
    select = spec.get("select")  # callable(files) -> chosen files
    if select:
        chosen = select(files)
    else:
        chosen = [f for f in files if not patterns or any(re.match(p, f["path"]) for p in patterns)]
    if max_bytes:
        acc, picked = 0, []
        for f in sorted(
            chosen,
            key=lambda f: (
                not f["path"].lower().endswith((".json", ".csv", ".txt", ".md")),
                f["path"],
            ),
        ):
            sz = f.get("size") or 0
            if acc + sz > max_bytes and not f["path"].lower().endswith(
                (".json", ".csv", ".txt", ".md")
            ):
                continue
            picked.append(f)
            acc += sz
        chosen = picked
    if not chosen:
        rec.update(status="BLOCKED", notes="no files matched")
        return
    dest = RAW_DIR / name / "hub"
    missing = [f for f in chosen if not (dest / f["path"]).exists()]
    total = sum(f.get("size") or 0 for f in missing)  # already-kept files don't count
    if not ctx.can_spend(total):
        rec.update(status="BLOCKED", notes=f"budget: need {total / 1e9:.1f} GB new, left less")
        return
    allow = [f["path"] for f in chosen]
    try:
        snapshot_download(
            repo,
            repo_type="dataset",
            local_dir=dest,
            allow_patterns=allow,
            token=TOKEN,
            max_workers=8,
        )
    except Exception as err:  # noqa: BLE001
        if "gated" in str(err).lower() or "401" in str(err):
            rec.update(status="GATED", notes=str(err))
        else:
            rec.update(status="ERROR", notes=str(err))
        return
    archives = {}
    for f in chosen:
        p = dest / f["path"]
        if p.exists() and (f.get("size") or 0) >= 1_000_000:
            archives[f["path"]] = sha256_file(p)
    rec["archives"] = archives
    rec["bytes"] = total
    parser = spec.get("parser")
    if parser:
        parser(ctx, spec, dest)
    rec["rows"] = sum(ctx._lang_counts.get(name, {}).values())
    rec["langs"] = ctx._lang_counts.get(name, {})
    if rec.get("status") == "PENDING":
        rec["status"] = "OK"


def handler_urls(ctx: Ctx, spec: dict) -> None:
    """Download direct URL archives (with resume) and run a parser."""
    name = spec["name"]
    rec = ctx.src(name)
    dest_dir = RAW_DIR / name
    dest_dir.mkdir(parents=True, exist_ok=True)
    archives = {}
    try:
        for url in spec["urls"]:
            fn = (
                re.sub(r"/content$", "", url.split("?")[0].rstrip("/")).split("/")[-1]
                or "download.bin"
            )
            dest = dest_dir / fn
            if not dest.exists():
                size = int(
                    http_request(url, headers={"Range": "bytes=0-0"})
                    .headers.get("Content-Range", "bytes 0-0/0")
                    .split("/")[-1]
                )
                if size and not ctx.can_spend(size):
                    rec.update(status="BLOCKED", notes=f"budget: {url} is {size / 1e9:.1f} GB")
                    return
                http_request(url, dest=dest)
            ctx.add_bytes(dest.stat().st_size)
            archives[fn] = sha256_file(dest)
    except Exception as err:  # noqa: BLE001
        rec.update(status="BLOCKED", notes=f"{type(err).__name__}: {err}")
        return
    rec["archives"] = archives
    parser = spec.get("parser")
    if parser:
        parser(ctx, spec, dest_dir)
    rec["rows"] = sum(ctx._lang_counts.get(name, {}).values())
    rec["langs"] = ctx._lang_counts.get(name, {})
    if rec.get("status") == "PENDING":
        rec["status"] = "OK"


def handler_record_only(ctx: Ctx, spec: dict) -> None:
    rec = ctx.src(spec["name"])
    rec["status"] = spec["status"]
    rec["notes"] = spec.get("notes", "")
    if spec.get("gated_check"):
        try:
            info = hf_repo_info(spec["gated_check"])
            if info.get("gated") and not TOKEN:
                rec["status"] = "GATED"
                rec["notes"] = f"{spec['gated_check']} gated={info.get('gated')}; set HF_TOKEN"
        except Exception as err:  # noqa: BLE001
            rec["notes"] += f" | info check failed: {err}"


# --------------------------------------------------------------------------- #
# Parsers for snapshot / url sources
# --------------------------------------------------------------------------- #
def parse_khatt_paragraphs(ctx: Ctx, spec: dict, dest: Path) -> None:
    name = spec["name"]
    img_tar = dest / "khatt-paragraphs-images.tar.gz"
    txt_tar = dest / "khatt-paragraphs-text.tar.gz"
    texts: dict[str, str] = {}
    with tarfile.open(txt_tar, "r:gz") as t:
        for m in t.getmembers():
            if m.isfile() and m.name.endswith(".txt"):
                stem = m.name.rsplit("/", 1)[-1][:-4]
                texts[stem] = t.extractfile(m).read().decode("cp1256", errors="replace").strip()
    cap = spec.get("cap", 2000)
    n = 0
    with tarfile.open(img_tar, "r:gz") as t:
        for m in t.getmembers():
            if n >= cap or not ctx.can_spend(1 << 20):
                break
            if not m.isfile() or not m.name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = m.name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            blob = t.extractfile(m).read()
            rel, w, h, _ = ctx.save_image(blob, name, "ar", stem)
            ctx.emit(
                name,
                {
                    "id": row_id(name, rel),
                    "source": name,
                    "language": "ar",
                    "image": rel,
                    "text": texts.get(stem),
                    "boxes": None,
                    "width": w,
                    "height": h,
                },
            )
            n += 1


def parse_hwr200(ctx: Ctx, spec: dict, dest: Path) -> None:
    name = spec["name"]
    ann = dest / "annotations.zip"
    if not ann.exists():
        ann = dest / "hub" / "annotations.zip"
    texts: dict[str, str] = {}
    with zipfile.ZipFile(ann) as z:
        for n in z.namelist():
            m = re.search(r"Originals/(\d+)/original\d+\.json", n)
            if m:
                d = json.loads(z.read(n))
                texts[m.group(1)] = d.get("full_text") or " ".join(
                    s.get("text", "") for s in d.get("sentences", [])
                )
    cap = spec.get("cap", 2500)
    n = 0
    for zip_name in spec.get("zips", ["hwr200_0_19.zip"]):
        zp = dest / zip_name
        if not zp.exists():
            zp = dest / "hub" / zip_name
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            members = [m for m in z.namelist() if m.lower().endswith((".jpg", ".png"))]
            for m in members:
                if n >= cap or not ctx.can_spend(1 << 20):
                    break
                wm = re.search(r"hw_dataset/(\d+)/", m)
                writer = wm.group(1) if wm else ""
                blob = z.read(m)
                stem = m.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                rel, w, h, _ = ctx.save_image(blob, name, "ru", f"{writer}-{stem}")
                ctx.emit(
                    name,
                    {
                        "id": row_id(name, rel),
                        "source": name,
                        "language": "ru",
                        "image": rel,
                        "text": texts.get(writer),
                        "boxes": None,
                        "width": w,
                        "height": h,
                    },
                )
                n += 1
        if n >= cap:
            break


def parse_nexdata5711(ctx: Ctx, spec: dict, dest: Path) -> None:
    name = spec["name"]
    hub = dest / "hub" if (dest / "hub").exists() else dest
    cap = spec.get("cap", 1500)  # images; each yields several word boxes
    n = 0
    for json_path in sorted(hub.rglob("*.json")):
        if n >= cap or not ctx.can_spend(1 << 20):
            break
        jpg = json_path.with_suffix(".jpg")
        if not jpg.exists():
            continue
        try:
            d = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:  # noqa: BLE001
            continue
        items = d.get("DataList") or []
        if not items:
            continue
        blob = jpg.read_bytes()
        rel, w, h, _ = ctx.save_image(
            blob, name, "ko", json_path.parent.name + "-" + json_path.stem
        )
        for j, it in enumerate(items):
            coords = it.get("coordinates") or []
            quad = [pt for poly in coords for pt in poly] if coords else None
            ctx.emit(
                name,
                {
                    "id": row_id(name, rel, j),
                    "source": name,
                    "language": "ko",
                    "image": rel,
                    "text": it.get("text"),
                    "boxes": [quad] if quad else None,
                    "width": w,
                    "height": h,
                },
            )
        n += 1


def parse_iiit_hw_words(ctx: Ctx, spec: dict, dest: Path) -> None:
    """IIIT-INDIC-HW-WORDS zip: ``<split>/<split>_gt.txt`` (``path\ttext``) + images."""
    name, lang = spec["name"], spec["language"]
    cap = spec.get("cap", 12000)
    n = 0
    for zp in sorted(dest.glob("*.zip")):
        split = zp.stem
        with zipfile.ZipFile(zp) as zf:
            gt = zf.read(f"{split}/{split}_gt.txt").decode("utf-8", errors="replace")
            for line in gt.splitlines():
                if n >= cap or not ctx.can_spend(1 << 20):
                    return
                path, _, text = line.partition("\t")
                if not path or not text:
                    continue
                blob = zf.read(f"{split}/{path.strip()}")
                stem = path.strip().rsplit(".", 1)[0].replace("/", "_")
                rel, w, h, _ = ctx.save_image(blob, name, lang, f"{split}-{stem}")
                ctx.emit(
                    name,
                    {
                        "id": row_id(name, rel, n),
                        "source": name,
                        "language": lang,
                        "image": rel,
                        "text": text.strip(),
                        "boxes": None,
                        "width": w,
                        "height": h,
                    },
                )
                n += 1


def parse_alto_lines(ctx: Ctx, spec: dict, dest: Path) -> None:
    """Zip of page images + ALTO XML (same stem): crop every ``TextLine`` box.

    Text = the line's ``String/@CONTENT`` joined by spaces. At most
    ``lines_per_page`` lines per page, so the cap spreads over many pages/hands.
    """
    import xml.etree.ElementTree as ET

    from PIL import Image

    name, lang = spec["name"], spec["language"]
    cap, per_page = spec.get("cap", 12000), spec.get("lines_per_page", 12)
    n = 0
    for zp in sorted(dest.glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            names = set(zf.namelist())
            for xml_name in sorted(x for x in names if x.lower().endswith(".xml")):
                if n >= cap or not ctx.can_spend(8 << 20):
                    return
                stem = xml_name.rsplit(".", 1)[0]
                img_name = next(
                    (
                        stem + e
                        for e in (".jpg", ".jpeg", ".png", ".tif", ".JPG")
                        if stem + e in names
                    ),
                    None,
                )
                if img_name is None:
                    continue
                try:
                    root = ET.fromstring(zf.read(xml_name))
                    page = Image.open(io.BytesIO(zf.read(img_name))).convert("RGB")
                except Exception:  # noqa: BLE001
                    continue
                k = 0
                for el in root.iter():
                    if not el.tag.endswith("TextLine") or k >= per_page or n >= cap:
                        continue
                    words = [s.get("CONTENT", "") for s in el.iter() if s.tag.endswith("String")]
                    text = " ".join(w for w in words if w).strip()
                    try:
                        x, y = float(el.get("HPOS")), float(el.get("VPOS"))
                        w, h = float(el.get("WIDTH")), float(el.get("HEIGHT"))
                    except (TypeError, ValueError):
                        continue
                    if len(text) < 3 or w < 2 * h or h < 12:
                        continue
                    pad = 0.15 * h
                    box = (
                        max(0, x - pad),
                        max(0, y - pad),
                        min(page.width, x + w + pad),
                        min(page.height, y + h + pad),
                    )
                    crop = page.crop(tuple(int(v) for v in box))
                    try:
                        rel, cw, ch, _ = ctx.save_pil(
                            crop, name, lang, f"{Path(stem).name}-{el.get('ID', k)}"
                        )
                    except OSError:
                        continue
                    ctx.emit(
                        name,
                        {
                            "id": row_id(name, rel, n),
                            "source": name,
                            "language": lang,
                            "image": rel,
                            "text": text[:2000],
                            "boxes": None,
                            "width": cw,
                            "height": ch,
                        },
                    )
                    k += 1
                    n += 1


def parse_icdar2015(ctx: Ctx, spec: dict, dest: Path) -> None:
    name = spec["name"]
    zips = {p.name: p for p in dest.glob("*.zip")}
    img_zips = [p for n, p in zips.items() if "images" in n]
    gt_zips = [p for n, p in zips.items() if "gt" in n.lower() or "GT" in n]
    cap = spec.get("cap", 12000)
    n = 0
    dims: dict[str, tuple[int, int]] = {}
    from PIL import Image

    def page_dims(zf, member):
        if member not in dims:
            with Image.open(io.BytesIO(zf.read(member))) as im:
                dims[member] = im.size
        return dims[member]

    for gz in gt_zips:
        with zipfile.ZipFile(gz) as zg:
            for gn in zg.namelist():
                if not gn.endswith(".txt"):
                    continue
                base = re.sub(r"^gt_", "", gn.split("/")[-1][:-4])
                # find matching image zip member
                img_member = None
                for iz in img_zips:
                    with zipfile.ZipFile(iz) as zi:
                        for cand in (f"img_{base}.jpg", f"{base}.jpg", f"img_{base}.png"):
                            if cand in zi.namelist():
                                img_member = (iz, cand)
                                break
                    if img_member:
                        break
                if not img_member:
                    continue
                iz, im = img_member
                with zipfile.ZipFile(iz) as zi:
                    blob = zi.read(im)
                    w, h = page_dims(zi, im)
                rel, w, h, _ = ctx.save_image(blob, name, "en", im.rsplit(".", 1)[0])
                for line in zg.read(gn).decode("utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    m = re.match(r'^([\d.,\-]+),"(.*)"\s*$', line)
                    if not m:
                        m2 = re.match(r"^([\d.,\-]+),(.*)$", line)
                        if not m2:
                            continue
                        nums, text = m2.group(1), m2.group(2).strip('"')
                    else:
                        nums, text = m.group(1), m.group(2)
                    pts = [float(x) for x in nums.rstrip(",").split(",")]
                    if len(pts) < 8 or len(pts) % 2:
                        continue
                    quad = [[pts[i], pts[i + 1]] for i in range(0, 8, 2)]
                    if n >= cap or not ctx.can_spend(1 << 20):
                        break
                    ctx.emit(
                        name,
                        {
                            "id": row_id(name, rel, n),
                            "source": name,
                            "language": "en",
                            "image": rel,
                            "text": None if text == "###" else text,
                            "boxes": [quad],
                            "width": w,
                            "height": h,
                        },
                    )
                    n += 1


def parse_hiertext(ctx: Ctx, spec: dict, dest: Path) -> None:
    name = spec["name"]
    # GT from google-research-datasets/hiertext (already downloaded as urls)
    gts = list(dest.glob("*.jsonl.gz")) + list(dest.glob("*.jsonl"))
    images: dict[str, tuple[str, int, int]] = {}

    for tgz in [p for p in dest.glob("*.tgz")]:
        prefix = tgz.name.split(".")[0]
        with tarfile.open(tgz, "r:gz") as t:
            for m in t.getmembers():
                if m.isfile() and m.name.lower().endswith((".jpg", ".png")):
                    iid = m.name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                    blob = t.extractfile(m).read()
                    rel, w, h, _ = ctx.save_image(blob, name, "en", f"{prefix}-{iid}")
                    images[iid] = (rel, w, h)
    cap = spec.get("cap", 20000)
    n = 0
    for gt in gts:
        opener = gzip.open if gt.suffix == ".gz" else open
        with opener(gt, "rt", encoding="utf-8") as fh:
            fh.read(4096)
            fh.seek(0)
            anns = None
            try:
                d = json.loads(fh.readline())  # jsonl line
                anns = [d]
                for line in fh:
                    if line.strip():
                        anns.append(json.loads(line))
            except json.JSONDecodeError:
                fh.seek(0)
                doc = json.load(fh)  # single pretty-printed COCO-style object
                anns = doc.get("annotations", [])
        for d in anns:
            if n >= cap or not ctx.can_spend(1 << 20):
                break
            iid = d.get("image_id")
            if iid not in images:
                continue
            rel, w, h = images[iid]
            for para in d.get("paragraphs", []):
                for line in para.get("lines", []):
                    for word in line.get("words", []):
                        if n >= cap:
                            break
                        verts = word.get("vertices") or []
                        if len(verts) < 4:
                            continue
                        quad = [[float(x), float(y)] for x, y in verts[:4]]
                        ctx.emit(
                            name,
                            {
                                "id": row_id(name, rel, n),
                                "source": name,
                                "language": "en",
                                "image": rel,
                                "text": word.get("text"),
                                "boxes": [quad],
                                "width": w,
                                "height": h,
                            },
                        )
                        n += 1


def parse_total_text(ctx: Ctx, spec: dict, dest: Path) -> None:
    name = spec["name"]
    hub = dest / "hub" if (dest / "hub").exists() else dest
    txt_dir = hub / "txt_format"
    img_dirs = (
        [d for d in (hub / "Images").iterdir() if d.is_dir()] if (hub / "Images").exists() else []
    )
    cap = spec.get("cap", 8000)
    n = 0
    if txt_dir.exists():
        for tp in sorted(txt_dir.rglob("*.txt")):
            if "__MACOSX" in tp.parts:
                continue
            if n >= cap or not ctx.can_spend(1 << 20):
                break
            stem = tp.stem.removeprefix("poly_gt_")  # poly_gt_img675.txt -> img675.jpg
            img_path = None
            for d in img_dirs:
                for ext in (".jpg", ".png", ".jpeg"):
                    cand = d / f"{stem}{ext}"
                    if cand.exists():
                        img_path = cand
                        break
                if img_path:
                    break
            if not img_path:
                continue
            blob = img_path.read_bytes()
            rel, w, h, _ = ctx.save_image(blob, name, "en", stem)
            for line in tp.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                # Total-Text txt format: x: [[..]], y: [[..]], ornt: [..], transcriptions: [u'..']
                m = re.match(
                    r"x:\s*\[\[([^\]]*)\]\],\s*y:\s*\[\[([^\]]*)\]\].*transcriptions:\s*\[u?'([^']*)'\]",
                    line,
                )
                if not m:
                    continue
                xs = [float(v) for v in m.group(1).split()]
                ys = [float(v) for v in m.group(2).split()]
                if len(xs) < 4 or len(xs) != len(ys):
                    continue
                pts = [[x, y] for x, y in zip(xs, ys)][:4]  # store as quad
                ctx.emit(
                    name,
                    {
                        "id": row_id(name, rel, n),
                        "source": name,
                        "language": "en",
                        "image": rel,
                        "text": m.group(3) or None,
                        "boxes": [pts],
                        "width": w,
                        "height": h,
                    },
                )
                n += 1


def parse_textocr(ctx: Ctx, spec: dict, dest: Path) -> None:
    """TextOCR annotations (+ image subset if the mirror ships images)."""
    name = spec["name"]
    hub = dest / "hub" if (dest / "hub").exists() else dest
    jsons = sorted(hub.glob("TextOCR_*.json"))
    img_root = None
    for cand in (hub / "test_images", hub / "images", hub / "Images", hub / "data"):
        if cand.exists():
            img_root = cand
            break
    cap = spec.get("cap", 8000)
    n = 0
    from PIL import Image  # noqa: F401

    for jp in jsons:
        d = json.loads(jp.read_text(encoding="utf-8"))
        imgs = d.get("imgs", {})
        anns = d.get("anns", {})
        for aid, ann in anns.items():
            if n >= cap or not ctx.can_spend(1 << 20):
                break
            iid = str(ann.get("image_id"))
            im = imgs.get(iid) or imgs.get(int(iid) if iid.isdigit() else -1)
            if not im or not img_root:
                continue
            cand = img_root / im.get("file_name", "")
            if not cand.exists():
                continue
            blob = cand.read_bytes()
            stem = cand.stem
            rel, w, h, _ = ctx.save_image(blob, name, "en", stem)
            pts = ann.get("points") or []
            quad = [[float(pts[i]), float(pts[i + 1])] for i in range(0, min(8, len(pts) - 1), 2)]
            ctx.emit(
                name,
                {
                    "id": row_id(name, rel, aid),
                    "source": name,
                    "language": "en",
                    "image": rel,
                    "text": ann.get("utf8_string"),
                    "boxes": [quad] if quad else None,
                    "width": w,
                    "height": h,
                },
            )
            n += 1


def parse_indic_wild(ctx: Ctx, spec: dict, dest: Path) -> None:
    name = spec["name"]
    hub = dest / "hub" if (dest / "hub").exists() else dest
    cap = spec.get("cap", 8000)
    # csv files map image paths -> text; images live in tar shards under images/<lang>/
    csvs = list(hub.rglob("*.csv"))
    text_by_img: dict[str, str] = {}
    for cp in csvs:
        try:
            lines = cp.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:  # noqa: BLE001
            continue
        if not lines:
            continue
        header = lines[0].lower()
        if "image" in header and ("text" in header or "label" in header or "transcript" in header):
            cols = lines[0].split(",")
            i_img = next(
                (
                    i
                    for i, c in enumerate(cols)
                    if "image" in c.lower() or "path" in c.lower() or c.lower() == "file"
                ),
                None,
            )
            i_txt = next(
                (
                    i
                    for i, c in enumerate(cols)
                    if "text" in c.lower() or "label" in c.lower() or "transcript" in c.lower()
                ),
                None,
            )
            if i_img is not None and i_txt is not None:
                for ln in lines[1:]:
                    parts = ln.split(",")
                    if len(parts) > max(i_img, i_txt):
                        text_by_img[parts[i_img].strip()] = parts[i_txt].strip()
    n = 0
    lang = spec.get("language", "hi")
    prefix = spec.get("member_prefix", "hin_")
    for tar in sorted(hub.rglob("*.tar")):
        if n >= cap or not ctx.can_spend(1 << 20):
            break
        with tarfile.open(tar, "r:") as t:
            for m in t.getmembers():
                if n >= cap:
                    break
                if not m.isfile() or not m.name.lower().endswith((".jpg", ".png", ".jpeg")):
                    continue
                # shards hold one script each (hin_, guj_, kan_ ...); keep only ours
                if not m.name.rsplit("/", 1)[-1].startswith(prefix):
                    continue
                # budget check only for members we save (a disk scan per skipped
                # member made foreign shards take hours on network storage)
                if not ctx.can_spend(1 << 20):
                    break
                key = m.name.lstrip("./")
                blob = t.extractfile(m).read()
                stem = m.name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                rel, w, h, _ = ctx.save_image(blob, name, lang, stem)
                ctx.emit(
                    name,
                    {
                        "id": row_id(name, rel),
                        "source": name,
                        "language": lang,
                        "image": rel,
                        "text": text_by_img.get(key) or text_by_img.get(m.name),
                        "boxes": None,
                        "width": w,
                        "height": h,
                    },
                )
                n += 1


class _ChainedShards(io.RawIOBase):
    """Read-only raw stream chaining several shard files, downloaded lazily."""

    def __init__(self, shards: list[str], meta_dir: Path, repo: str, ctx: Ctx, downloaded: list):
        self.shards = shards
        self.meta_dir = meta_dir
        self.repo = repo
        self.ctx = ctx
        self.downloaded = downloaded
        self.idx = 0
        self.fh = None

    def _open_next(self) -> bool:
        while self.idx < len(self.shards):
            shard = self.shards[self.idx]
            tmp = self.meta_dir / shard
            if not tmp.exists():
                if not self.ctx.can_spend(6 << 30):
                    return False
                url = f"https://huggingface.co/datasets/{self.repo}/resolve/main/{shard}"
                http_request(url, dest=tmp)
                self.downloaded[0] += tmp.stat().st_size
                self.ctx.add_bytes(tmp.stat().st_size)
            self.fh = open(tmp, "rb")
            return True
        return False

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        out = b""
        while n < 0 or len(out) < n:
            if self.fh is None:
                if not self._open_next():
                    break
            want = (1 << 20) if n < 0 else (n - len(out))
            chunk = self.fh.read(want)
            if not chunk:
                self.fh.close()
                self.fh = None
                self.idx += 1
                continue
            out += chunk
            if n >= 0 and len(out) >= n:
                break
        return out

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
        super().close()


def parse_synthdog(ctx: Ctx, spec: dict) -> None:
    """Subset of WueNLP/Synthdog-Multilingual-100 (~82 GB total; we take caps).

    The repo ships one big ``images.tar.gz`` split into 5 GB shards
    (``images.tar.gz.aa`` ...) plus a separate ``images_non_latin.tar.gz``.
    Metadata jsonl files map image_id -> label/language. We stream the
    (chained) tar and extract only the wanted members.
    """
    from huggingface_hub import hf_hub_download

    name = spec["name"]
    rec = ctx.src(name)
    repo = spec["repo"]
    cap = spec.get("cap", 3000)
    langs = spec.get("langs", TARGET_LANGS)
    meta_dir = RAW_DIR / name
    meta_dir.mkdir(parents=True, exist_ok=True)
    wanted: dict[str, list[tuple[str, str]]] = {lang: [] for lang in langs}
    for jf in spec["jsonl_files"]:
        p = meta_dir / jf.split("/")[-1]
        if not p.exists():
            p = Path(
                hf_hub_download(repo, jf, repo_type="dataset", token=TOKEN, local_dir=meta_dir)
            )
        rec.setdefault("archives", {})[jf] = sha256_file(p)
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                lang = norm_lang(d.get("language"))
                if lang and len(wanted[lang]) < cap:
                    wanted[lang].append((d["image_id"], d.get("label")))
    remaining = {lang: len(v) for lang, v in wanted.items()}
    total_wanted = sum(remaining.values())
    if total_wanted == 0:
        rec.update(status="OK", rows=0, notes="nothing wanted")
        return
    path2meta = {iid: (lang, label) for lang, v in wanted.items() for iid, label in v}
    groups = spec["shard_groups"]  # list of shard-lists; each group is one tar stream
    downloaded = [0]

    for group in groups:
        if all(c == 0 for c in remaining.values()):
            break
        chain = _ChainedShards(group, meta_dir, repo, ctx, downloaded)
        try:
            with tarfile.open(fileobj=chain, mode="r|gz") as t:
                for m in t:
                    if all(c == 0 for c in remaining.values()):
                        break
                    if not m.isfile():
                        continue
                    meta = path2meta.get(m.name) or path2meta.get(
                        m.name.replace("images_non_latin/", "images/", 1)
                    )
                    if not meta:
                        continue
                    lang, label = meta
                    blob = t.extractfile(m).read()
                    stem = m.name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                    rel, w, h, _ = ctx.save_image(blob, name, lang, stem)
                    ctx.emit(
                        name,
                        {
                            "id": row_id(name, rel),
                            "source": name,
                            "language": lang,
                            "image": rel,
                            "text": label,
                            "boxes": None,
                            "width": w,
                            "height": h,
                        },
                    )
                    remaining[lang] -= 1
        except (tarfile.ReadError, EOFError) as err:
            rec.setdefault("notes", "")
            rec["notes"] += f" | tar group {group[0]}..{group[-1]}: {err}"
            break
        finally:
            chain.close()
        # free shard space once its group is exhausted
        if all(c == 0 for c in remaining.values()):
            for s in group:
                (meta_dir / s).unlink(missing_ok=True)
    rec["rows"] = sum(ctx._lang_counts.get(name, {}).values())
    rec["langs"] = ctx._lang_counts.get(name, {})
    rec["bytes"] = downloaded[0]
    if rec["rows"] > 0:
        rec["status"] = "OK"
    elif rec.get("status") == "PENDING":
        rec["status"] = "OK"


# --------------------------------------------------------------------------- #
# Source specifications
# --------------------------------------------------------------------------- #
def coco_boxes(row):
    """howard-hou/COCO-Text: one row per word box (normalized coords)."""
    w = row.get("image_width") or 0
    h = row.get("image_height") or 0
    out = []
    for info in row.get("ocr_info") or []:
        bb = info.get("bounding_box") or {}
        x, y = bb.get("top_left_x", 0) * w, bb.get("top_left_y", 0) * h
        bw, bh = bb.get("width", 0) * w, bb.get("height", 0) * h
        if bw <= 0 or bh <= 0:
            continue
        quad = [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]
        out.append((quad, info.get("word")))
    return out


def rukopys_boxes(row):
    out = []
    for reg in row.get("regions") or []:
        bbox = reg.get("bbox") or []
        if len(bbox) != 4:
            continue
        x, y, bw, bh = bbox
        quad = [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]
        out.append((quad, reg.get("text")))
    return out


SOURCES: list[dict] = [
    # ---------------- handwriting line/word sets (HF streaming) ----------- #
    {
        "name": "iam_line",
        "handler": "hf_stream",
        "repo": "Teklia/IAM-line",
        "language": "en",
        "cap": 9000,
        "splits": ["train", "validation", "test"],
        "license": "mit",
    },
    {
        "name": "rimes_line",
        "handler": "hf_stream",
        "repo": "Teklia/RIMES-2011-line",
        "language": "fr",
        "cap": 9000,
        "splits": ["train", "validation", "test"],
        "license": "mit",
    },
    {
        "name": "casia_hwdb2_line",
        "handler": "hf_stream",
        "repo": "Teklia/CASIA-HWDB2-line",
        "language": "zh",
        "cap": 12000,
        "splits": ["train"],
        "license": "mit",
    },
    {
        "name": "khatt_lines",
        "handler": "hf_stream",
        "repo": "Teklia/KHATT_v1.0",
        "language": "ar",
        "cap": 7000,
        "splits": ["train", "validation", "test"],
        "license": "mit",
    },
    {
        "name": "thai_lines",
        "handler": "hf_stream",
        "repo": "iapp/thai_handwriting_dataset",
        "language": "th",
        "cap": 12000,
        "splits": ["train"],
        "license": "apache-2.0",
    },
    {
        "name": "de_lines",
        "handler": "hf_stream",
        "repo": "fhswf/german_handwriting",
        "language": "de",
        "cap": 10854,
        "splits": ["train"],
        "license": "afl-3.0",
    },
    {
        "name": "et_lines",
        "handler": "hf_stream",
        "repo": "Rahvusarhiiv/et_handwriting_recognition",
        "language": "et",
        "cap": 20000,
        "splits": ["train"],
        "license": "cc0-1.0",
    },
    {
        "name": "cs_synth",
        "handler": "hf_stream",
        "repo": "Empatixx/synth-text-recognition-cs",
        "language": "cs",
        "cap": 12000,
        "splits": ["train"],
        "license": "not stated",
    },
    {
        "name": "hi_lines",
        "handler": "hf_stream",
        "repo": "hari31416/hindi-english-line-ocr",
        "config": "v4",
        "language": "hi",
        "cap": 8000,
        "splits": ["train"],
        "license": "other",
        "text_fields": ["reference"],
    },
    {
        "name": "vi_lines",
        "handler": "hf_stream",
        "repo": "HenryBui/vietnamese_handwriting_line_ocr",
        "language": "vi",
        "cap": 8000,
        "splits": ["train"],
        "license": "not stated",
    },
    {
        "name": "tr_words",
        "handler": "hf_stream",
        "repo": "orkungedik/ocr_turkish_word_dataset",
        "language": "tr",
        "cap": 12000,
        "splits": ["train"],
        "license": "not stated",
    },
    {
        "name": "it_words",
        "handler": "hf_stream",
        "repo": "rk574/i8n_ocr_italian_only",
        "language": "it",
        "cap": 8000,
        "splits": ["train"],
        "license": "not stated",
    },
    {
        "name": "pt_images",
        "handler": "hf_stream",
        "repo": "mazafard/portuguese-ocr-dataset",
        "language": "pt",
        "cap": 8000,
        "splits": ["train", "validation", "test"],
        "license": "mit",
        "text_fields": [],
    },
    {
        "name": "ko_notes",
        "handler": "hf_stream",
        "repo": "HumynLabs/Korean_Handwritten_Notes_Dataset",
        "language": "ko",
        "cap": 6000,
        "splits": ["train"],
        "license": "cc-by-4.0",
        "text_fields": [],
    },
    {
        "name": "he_chars",
        "handler": "hf_stream",
        "repo": "sivan22/hebrew-handwritten-characters",
        "language": "he",
        "cap": 4000,
        "splits": ["train"],
        "license": "cc-by-3.0",
        "label_field": "label",
        "text_fields": [],
    },
    {
        "name": "kmnist_ja",
        "handler": "hf_stream",
        "repo": "tanganke/kmnist",
        "language": "ja",
        "cap": 30000,
        "splits": ["train"],
        "license": "cc-by-sa-4.0",
        "label_field": "label",
        "text_fields": [],
    },
    {
        "name": "pl_pages",
        "handler": "hf_stream",
        "repo": "brezgis/samogita-records",
        "language": "pl",
        "cap": 350,
        "splits": ["train"],
        "license": "other",
        "text_fields": [],
    },
    {
        "name": "da_diem",
        "handler": "hf_stream",
        "repo": "RA-Data-Science/DiEm_HTR",
        "language": "da",
        "cap": 6000,
        "splits": ["train"],
        "license": "cc-by-4.0",
        "text_fields": ["alto"],
    },
    {
        "name": "cocotext_v2_str",
        "handler": "hf_stream",
        "repo": "Bekhouche/COCO-Text_V2_STR",
        "language": "en",
        "cap": 6000,
        "splits": ["train", "valid"],
        "license": "not stated",
    },
    {
        "name": "cocotext_words",
        "handler": "hf_stream",
        "repo": "howard-hou/COCO-Text",
        "language": "en",
        "cap": 9000,
        "splits": ["train", "validation"],
        "license": "not stated",
        "text_fields": [],
        "box_fn": coco_boxes,
    },
    {
        "name": "evarest_ar",
        "handler": "hf_stream",
        "repo": "Melaraby/EvArEST-dataset-for-Arabic-scene-text-recognition",
        "language": "ar",
        "cap": 4000,
        "splits": ["train", "validation", "test"],
        "license": "bsd-3-clause",
        "image_field": "image_bytes",
        "text_fields": ["full_text"],
    },
    {
        "name": "rukopys_uk",
        "handler": "hf_stream",
        "repo": "UkrainianCatholicUniversity/rukopys",
        "config": "full",
        "language": "uk",
        "cap": 9000,
        "splits": ["train", "silver"],
        "license": "cc-by-4.0",
        "text_fields": [],
        "box_fn": rukopys_boxes,
        "lang_field": None,
    },
    # ---------------- P2: real handwriting for scripts seen only printed / as letters
    {
        "name": "iiit_hw_words_hi",
        "handler": "urls",
        "license": "research (IIIT-INDIC-HW-WORDS)",
        "language": "hi",
        "urls": [
            "https://cdn.iiit.ac.in/cdn/ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/"
            "hindi/IIIT-INDIC-HW-WORDS-Devanagari/test.zip"
        ],
        "parser": parse_iiit_hw_words,
        "cap": 12000,
    },
    {
        "name": "matan_he_words",
        "handler": "hf_stream",
        "repo": "cyttic/matan-hebrew-handwriting-words",
        "language": "he",
        "cap": 12000,
        "splits": ["train"],
        "license": "other",
    },
    # ---------------- P2b: second handwriting sources / new languages (HF search 2026-12-02)
    {
        "name": "ja_office_memo",
        "handler": "hf_stream",
        "repo": "IngCrowd/japanese-handwriting-office-memo",
        "language": "ja",
        "cap": 6000,
        "splits": ["train"],
        "text_fields": [],
        "license": "cc-by-nc-4.0",
    },
    {
        "name": "el_manuscript_lines",
        "handler": "hf_stream",
        "repo": "nomikos-project/greek-manuscript-htr",
        "language": "el",
        "cap": 6000,
        "splits": ["train"],
        "text_fields": ["text"],
        "license": "other",
    },
    {
        "name": "ru_hw_pages",
        "handler": "hf_stream",
        "repo": "rustensai/russian-handwriting-ocr",
        "language": "ru",
        "cap": 6000,
        "splits": ["train", "validation"],
        "text_fields": [],
        "license": "not stated",
    },
    {
        "name": "th_hw_textdisjoint",
        "handler": "hf_stream",
        "repo": "sivakorn-su/thai-handwriting-textdisjoint-v1",
        "language": "th",
        "cap": 6000,
        "splits": ["train", "test"],
        "text_fields": ["text"],
        "license": "apache-2.0",
    },
    {
        "name": "vi_hw_ocr",
        "handler": "hf_stream",
        "repo": "manhha2502/Vietnamese_Handwriting_OCR",
        "language": "vi",
        "cap": 6000,
        "splits": ["train", "test"],
        "text_fields": ["content"],
        "license": "not stated",
    },
    {
        "name": "uk_hw_pages",
        "handler": "hf_stream",
        "repo": "JustQuiteMadMax/ukrainian-handwritten-text-full-pages",
        "language": "uk",
        "cap": 6000,
        "splits": ["train"],
        "text_fields": ["text"],
        "license": "cc-by-4.0",
    },
    {
        "name": "da_modern_pages",
        "handler": "hf_stream",
        "repo": "RA-Data-Science/modern-danish-handwriting",
        "language": "da",
        "cap": 6000,
        "splits": ["train"],
        "text_fields": [],
        "license": "cc-by-4.0",
    },
    {
        "name": "pt_hist_pages",
        "handler": "hf_stream",
        "repo": "SSamDav/portuguese-handwriting-16th-19th",
        "language": "pt",
        "cap": 6000,
        "splits": ["train", "val"],
        "text_fields": [],
        "license": "cc-by-4.0",
    },
    {
        "name": "es_hist_pages",
        "handler": "hf_stream",
        "repo": "Ak137/Handwritten_Historical_Spanish",
        "language": "es",
        "cap": 6000,
        "splits": ["train", "validation", "test"],
        "text_fields": ["text"],
        "license": "not stated",
    },
    # ---------------- P2c: deep search (+ HTR-United / Zenodo) (HF native-language/org sweep, 2026-12-02)
    {
        "name": "he_biblia_lines",
        "handler": "urls",
        "license": "cc-by-nc-sa-4.0 (BiblIA, zenodo 5167263)",
        "language": "he",
        "urls": ["https://zenodo.org/api/records/5167263/files/BiblIA_dataset.zip/content"],
        "parser": parse_alto_lines,
        "cap": 12000,
        "lines_per_page": 40,
    },
    {
        "name": "de_fhswf_lines",
        "handler": "hf_stream",
        "repo": "fhswf/german_handwriting",
        "language": "de",
        "cap": 12000,
        "splits": ["train"],
        "text_fields": ["text"],
        "license": "afl-3.0",
    },
    {
        "name": "de_kurrent_xix_lines",
        "handler": "hf_stream",
        "repo": "dh-unibe/image-text_kurrent-xix-lines",
        "language": "de",
        "cap": 8000,
        "splits": ["train"],
        "text_fields": ["text"],
        "license": "mit",
    },
    {
        "name": "ar_khatt_lines",
        "handler": "hf_stream",
        "repo": "Teklia/KHATT_v1.0",
        "language": "ar",
        "cap": 12000,
        "splits": ["train", "validation", "test"],
        "text_fields": ["text"],
        "license": "research-only",
    },
    {
        "name": "catmus_modern_hw",
        "handler": "hf_stream",
        "repo": "CATMuS/modern",
        "cap": 8000,
        "splits": ["train", "validation", "test"],
        "text_fields": ["text"],
        "license": "cc-by-4.0",
        "lang_field": "language",
        "image_field": "im",
        "where": {"writing_type": "handwritten"},
    },
    {
        "name": "sv_riksarkivet_police_lines",
        "handler": "hf_stream",
        "repo": "Riksarkivet/goteborgs_poliskammare_fore_1900_lines",
        "language": "sv",
        "cap": 12000,
        "splits": ["train"],
        "text_fields": ["transcription"],
        "license": "not stated",
    },
    {
        "name": "sv_riksarkivet_svea_lines",
        "handler": "hf_stream",
        "repo": "Riksarkivet/svea_hovratt_lines",
        "language": "sv",
        "cap": 6000,
        "splits": ["train"],
        "text_fields": ["transcription"],
        "license": "not stated",
    },
    {
        "name": "nl_voc_lines",
        "handler": "hf_stream",
        "repo": "rjadr/VOC_HTR",
        "language": "nl",
        "cap": 12000,
        "splits": ["train"],
        "text_fields": ["text"],
        "license": "cc-by-4.0 (VOC GT, zenodo 6414086)",
    },
    # ---------------- mega-set subsets ------------------------------------- #
    {
        "name": "docatlas_subset",
        "handler": "hf_filter",
        "repo": "ahmedheakl/docatlas_instruct",
        "lang_field": "language",
        "text_field": "markdown",
        "cap": 1200,
        "license": "cc-by-4.0",
        "langs": TARGET_LANGS,
    },
    {
        "name": "synthdog_subset",
        "handler": "synthdog",
        "repo": "WueNLP/Synthdog-Multilingual-100",
        "license": "apache-2.0",
        "cap": 2500,
        "langs": TARGET_LANGS,
        "jsonl_files": ["synthdog_en.jsonl", "synthdog_ml.jsonl"],
        "shard_groups": [
            ["images_non_latin.tar.gz"],
            [
                f"images.tar.gz.{s}"
                for s in [
                    "aa",
                    "ab",
                    "ac",
                    "ad",
                    "ae",
                    "af",
                    "ag",
                    "ah",
                    "ai",
                    "aj",
                    "ak",
                    "al",
                    "am",
                    "an",
                ]
            ],
        ],
    },
    # ---------------- snapshot + local parse ------------------------------- #
    {
        "name": "khatt_paragraphs",
        "handler": "snapshot",
        "repo": "a-alnaggar/khatt-paragraphs",
        "license": "apache-2.0",
        "cap": 2000,
        "parser": parse_khatt_paragraphs,
        "patterns": ["khatt-paragraphs-images.tar.gz", "khatt-paragraphs-text.tar.gz"],
    },
    {
        "name": "hwr200_ru",
        "handler": "snapshot",
        "repo": "AntiplagiatCompany/HWR200",
        "license": "apache-2.0",
        "cap": 2500,
        "zips": ["hwr200_0_19.zip"],
        "parser": parse_hwr200,
        "patterns": ["annotations.zip", "hwr200_0_19.zip"],
    },
    {
        "name": "nexdata5711_ko",
        "handler": "snapshot",
        "repo": "Nexdata-kr/5711-Images-Korean-Handwriting-OCR-Dataset",
        "license": "not stated",
        "cap": 1500,
        "parser": parse_nexdata5711,
        "max_bytes": 3 * 1_000_000_000,
        "patterns": [r".*\.json$", r".*\.jpg$"],
    },
    {
        "name": "aarhus_da",
        "handler": "hf_stream",
        "repo": "aarhus-city-archives/historical-danish-handwriting",
        "license": "cc-by-4.0",
        "cap": 4000,
        "splits": ["train"],
        "language": "da",
        "text_fields": ["alto"],
    },
    {
        "name": "el_lines",
        "handler": "hf_stream",
        "repo": "fffoivos/greek-ocr-lines",
        "config": "real",
        "license": "not stated",
        "cap": 8000,
        "splits": ["train"],
        "language": "el",
    },
    {
        "name": "kat57_nordic",
        "handler": "record",
        "status": "SKIPPED",
        "license": "cc-by-4.0",
        "notes": "tadad/kat57-ground-truth (sv/de/en/fr/da/no catalogue cards, 36 GB) has no per-row "
        "language column (image/reference/lines only) -> cannot tag rows per language; "
        "sv/da covered via docatlas + Synthdog + aarhus/DiEm instead",
    },
    {
        "name": "indic_hw_wild_hi",
        "handler": "snapshot",
        "repo": "evanilalitha/IIIT-INDIC-HW-WILD",
        "license": "other",
        "cap": 8000,
        "parser": parse_indic_wild,
        "max_bytes": 2_500_000_000,
        "patterns": [r".*\.csv$", r"images/hindi/.*"],
        "language": "hi",
        "member_prefix": "hin_",
    },
    # ---------------- direct URL archives ---------------------------------- #
    {
        "name": "icdar2015_en",
        "handler": "urls",
        "license": "research (RRC ch=4)",
        "urls": [
            "https://huggingface.co/datasets/dlxjj/ICDAR2015/resolve/main/ch4_training_images.zip",
            "https://huggingface.co/datasets/dlxjj/ICDAR2015/resolve/main/ch4_training_localization_transcription_gt.zip",
            "https://huggingface.co/datasets/dlxjj/ICDAR2015/resolve/main/ch4_test_images.zip",
            "https://huggingface.co/datasets/dlxjj/ICDAR2015/resolve/main/Challenge4_Test_Task1_GT.zip",
        ],
        "parser": parse_icdar2015,
        "cap": 12000,
    },
    {
        "name": "hiertext_en",
        "handler": "urls",
        "license": "research (RRC ch=18)",
        "urls": [
            "https://raw.githubusercontent.com/google-research-datasets/hiertext/main/gt/train.jsonl.gz",
            "https://raw.githubusercontent.com/google-research-datasets/hiertext/main/gt/validation.jsonl.gz",
            "https://raw.githubusercontent.com/google-research-datasets/hiertext/main/gt/test.jsonl.gz",
            "https://huggingface.co/datasets/1398listener/Hiertext/resolve/main/train.tgz",
            "https://huggingface.co/datasets/1398listener/Hiertext/resolve/main/test.tgz",
        ],
        "parser": parse_hiertext,
        "cap": 20000,
    },
    {
        "name": "total_text_en",
        "handler": "snapshot",
        "license": "not stated (original: CC BY-NC-SA)",
        "repo": "yunusserhat/Total-Text-Dataset",
        "cap": 8000,
        "parser": parse_total_text,
        "max_bytes": 3_000_000_000,
        "patterns": [r"txt_format/.*", r"groundtruth_textregion/.*", r"Images/.*"],
    },
    {
        "name": "textocr_en",
        "handler": "snapshot",
        "license": "cc-by-4.0 (annotations)",
        "repo": "yunusserhat/TextOCR-Dataset",
        "cap": 8000,
        "parser": parse_textocr,
        "max_bytes": 2_500_000_000,
        "patterns": [r"TextOCR_.*\.json$", r"test_images/.*"],
    },
    # ---------------- recorded-only (no download) -------------------------- #
    # gated HF sets: real downloads once the gate is accepted on the dataset
    # page AND HF_TOKEN is set; otherwise the handler records them as GATED
    {
        "name": "ivrit_ai_he",
        "handler": "hf_stream",
        "repo": "ivrit-ai/hebrew-handwriting-ocr-benchmark",
        "config": "lines",
        "language": "he",
        "cap": 20000,
        "splits": ["test"],
        "text_fields": ["text", "transcription", "label"],
        "license": "other",
        "notes": "he line-level benchmark; accept the gate on the HF page + set HF_TOKEN",
    },
    {
        "name": "viet_htr_vi",
        "handler": "hf_stream",
        "repo": "5CD-AI/VietHTR-Line",
        "language": "vi",
        "cap": 20000,
        "splits": ["train"],
        "license": "cc-by-nc-nd",
        "notes": "60k vi lines (CC BY-NC-ND: train only, no redistribution); "
        "accept the gate on the HF page + set HF_TOKEN",
    },
    {
        "name": "ocr_mlt_50m",
        "handler": "record",
        "status": "BLOCKED",
        "license": "apache-2.0",
        "notes": "interfaze-ai/ocr-mlt-50m HF repo is a placeholder (50-row sample; all card links dead). "
        "Full 50.2M pairs / ~2.3 TB not publicly hosted -> BLOCKED",
    },
    {
        "name": "mlt2017",
        "handler": "record",
        "status": "NEEDS-REGISTRATION",
        "license": "research",
        "notes": "ICDAR 2017 MLT ch=8 (9 langs, word-level language tags, ~12 GB): "
        "https://rrc.cvc.uab.es/?ch=8&com=downloads (free RRC account)",
    },
    {
        "name": "mlt2019",
        "handler": "record",
        "status": "NEEDS-REGISTRATION",
        "license": "research",
        "notes": "ICDAR 2019 MLT ch=15 (10 langs incl. ar/bn/hi, ~12 GB real + 400k synth): "
        "https://rrc.cvc.uab.es/?ch=15&com=downloads (free RRC account); synth mirror: "
        "https://gas.graviti.com/dataset/graviti/MLT2019",
    },
    {
        "name": "rrc_direct",
        "handler": "record",
        "status": "BLOCKED",
        "license": "research",
        "notes": "rrc.cvc.uab.es refused direct connection from this host (bot-block) -> used HF mirrors "
        "dlxjj/ICDAR2015 + 1398listener/Hiertext instead. Direct zips: "
        "https://rrc.cvc.uab.es/downloads/ch4_training_images.zip etc.",
    },
    {
        "name": "pero_haczech_cs",
        "handler": "record",
        "status": "TODO",
        "license": "research",
        "notes": "PERO / HaCzech not mirrored on HF; LINDAT registration: "
        "https://lindat.mff.cuni.cz/repository/xmlui/handle/11234/1-3174 (HaCzech)",
    },
    {
        "name": "scut_hccdoc_zh",
        "handler": "record",
        "status": "TODO",
        "license": "non-commercial form",
        "notes": "12k camera-captured zh document photos: https://github.com/HCIILAB/SCUT-HCCDoc_Dataset_Release "
        "(signed form; train set encrypted)",
    },
    {
        "name": "khayyam_fa",
        "handler": "record",
        "status": "TODO",
        "license": "open",
        "notes": "Khayyam Persian handwriting not on HF (only challenge poems). fa not in target-30; "
        "alternatives on HF: MrFarahmand/DastKhat (cc-by-4.0), Reza2kn/persian-handwriting-pages-369k",
    },
    {
        "name": "nust_uhwr_ur",
        "handler": "record",
        "status": "TODO",
        "license": "open",
        "notes": "NUST-UHWR ur lines on Zenodo (record search 'NUST-UHWR'); ur not in target-30; "
        "HF mirror: nubuwwat/khatme-nubuwwat-ocr-dataset (printed ur books)",
    },
    {
        "name": "iiit_indic_hw_words",
        "handler": "record",
        "status": "TODO",
        "license": "research",
        "notes": "IIIT-INDIC-HW-WORDS official: https://cvit.iiit.ac.in/research/projects/cvit-projects/"
        "iiit-indic-hw-words (form). HF mirror used: evanilalitha/IIIT-INDIC-HW-WILD",
    },
]


def handler_hf_files_khatt(ctx: Ctx, spec: dict) -> None:
    """johnlockejrr/KHATT_v1.0_dataset: raw line jpgs + *_ids.txt / *_text.txt."""
    from huggingface_hub import snapshot_download

    name, repo = spec["name"], spec["repo"]
    rec = ctx.src(name)
    try:
        info = hf_repo_info(repo)
        if info.get("gated") and not TOKEN:
            rec.update(status="GATED", notes="gated; set HF_TOKEN")
            return
        dest = RAW_DIR / name / "hub"
        snapshot_download(repo, repo_type="dataset", local_dir=dest, token=TOKEN, max_workers=8)
    except Exception as err:  # noqa: BLE001
        rec.update(status="BLOCKED", notes=str(err)[:300])
        return
    import tarfile as _tar

    cfg = dest / "config_files.tar.bz2"
    texts: dict[str, str] = {}
    if cfg.exists():
        with _tar.open(cfg, "r:bz2") as t:
            for m in t.getmembers():
                if m.name.endswith("_text.txt"):
                    for line in t.extractfile(m).read().decode("utf-8", "replace").splitlines():
                        parts = line.split(" ", 1)
                        if len(parts) == 2:
                            texts[parts[0].strip()] = parts[1].strip()
    cap = spec.get("cap", 7000)
    split_map = {"train": "train", "validation": "val", "test": "test"}
    n = 0
    for split, folder in split_map.items():
        ids_file = None
        for cand in (dest / f"{folder}_ids.txt",):
            if cand.exists():
                ids_file = cand
        # ids live inside the tar; fall back to listing images
        if ids_file is None and texts:
            ids = sorted(k for k in texts if k.startswith(folder + "/"))
        else:
            ids = []
            if ids_file:
                ids = [ln.strip() for ln in ids_file.read_text().splitlines() if ln.strip()]
            else:
                ids = sorted(k for k in texts if k.startswith(folder + "/"))
        for iid in ids:
            if n >= cap or not ctx.can_spend(1 << 20):
                break
            img_path = dest / "data" / f"{iid}.jpg"
            if not img_path.exists():
                continue
            blob = img_path.read_bytes()
            rel, w, h, _ = ctx.save_image(blob, name, "ar", iid.replace("/", "-"))
            ctx.emit(
                name,
                {
                    "id": row_id(name, rel),
                    "source": name,
                    "language": "ar",
                    "image": rel,
                    "text": texts.get(iid),
                    "boxes": None,
                    "width": w,
                    "height": h,
                },
            )
            n += 1
    rec["rows"] = sum(ctx._lang_counts.get(name, {}).values())
    rec["langs"] = ctx._lang_counts.get(name, {})
    if rec.get("status") == "PENDING":
        rec["status"] = "OK"


HANDLERS = {
    "hf_stream": handler_hf_stream,
    "hf_filter": handler_hf_filter,
    "snapshot": handler_snapshot,
    "urls": handler_urls,
    "synthdog": parse_synthdog,
    "record": handler_record_only,
    "hf_files_khatt": handler_hf_files_khatt,
}


# --------------------------------------------------------------------------- #
# Registry rendering
# --------------------------------------------------------------------------- #
def write_registry(ctx: Ctx) -> None:
    lines = [
        "# REGISTRY — P0 downloaded datasets (LR model)",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} by `scripts/download_p0.py`",
        "",
        "Statuses: OK (downloaded+parsed) / GATED (needs HF_TOKEN) / BLOCKED (unreachable) / "
        "NEEDS-REGISTRATION (RRC account) / TODO (form or not mirrored).",
        "",
        "| dataset | source URL | license | local path | size | rows | status | sha256 (kept archives) | notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for spec in SOURCES:
        name = spec["name"]
        rec = ctx.state["sources"].get(name, {})
        if spec["handler"] in ("hf_stream", "hf_filter", "synthdog"):
            url = f"https://huggingface.co/datasets/{spec['repo']}"
        elif spec["handler"] == "snapshot":
            url = f"https://huggingface.co/datasets/{spec['repo']}"
        elif spec["handler"] == "urls":
            url = spec["urls"][0].rsplit("/", 1)[0] + "/"
        else:
            url = spec.get("notes", "")[:80]
        path = (
            f"data/raw/{name}"
            if (RAW_DIR / name).exists()
            else "data/processed/rows/%s.jsonl" % name
        )
        size = rec.get("bytes", 0)
        img_dir = IMAGES_DIR / name
        if img_dir.exists():
            img_bytes = sum(p.stat().st_size for p in img_dir.rglob("*") if p.is_file())
            size = max(size, img_bytes)
        if not size:
            rp = ROWS_DIR / f"{name}.jsonl"
            if rp.exists():
                size = rp.stat().st_size
        rows = rec.get("rows", 0)
        status = rec.get("status", "PENDING")
        if status == "OK" and rows > 0:
            notes = spec.get("notes", "")  # drop stale error notes from earlier runs
        else:
            notes = (rec.get("notes") or spec.get("notes", ""))[:160]
        shas = rec.get("archives", {})
        sha_str = "; ".join(f"`{k}`={v[:12]}…" for k, v in list(shas.items())[:6])
        lic = spec.get("license", "-")
        lines.append(
            f"| {name} | {url} | {lic} | `{path}` | {size / 1e9:.2f} GB | {rows} | {status} | {sha_str} | {notes} |"
        )
    lines += [
        "",
        "## Per-language row counts (from state)",
        "",
        "| lang | rows |",
        "|---|---|",
    ]
    per_lang: dict[str, int] = {}
    for name, rec in ctx.state["sources"].items():
        for lang, cnt in (rec.get("langs") or {}).items():
            per_lang[lang] = per_lang.get(lang, 0) + cnt
    for lang in TARGET_LANGS:
        lines.append(f"| {lang} | {per_lang.get(lang, 0)} |")
    lines.append("")
    REGISTRY_PATH.write_text("\n".join(lines))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", help="comma-separated source names to run")
    ap.add_argument("--skip", help="comma-separated source names to skip")
    ap.add_argument("--budget-gb", type=float, default=80.0)
    ap.add_argument("--force", action="store_true", help="re-run even finished sources")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for s in SOURCES:
            print(f"{s['name']:24s} {s['handler']:10s} {s.get('repo', s.get('status', ''))}")
        return 0

    ctx = Ctx(budget_gb=args.budget_gb, force=args.force)
    only = set(args.only.split(",")) if args.only else None
    skip = set(args.skip.split(",")) if args.skip else set()
    print(
        f"budget: {args.budget_gb:.0f} GB; disk now: {ctx.disk_usage() / 1e9:.2f} GB; "
        f"HF_TOKEN={'set' if TOKEN else 'NOT set'}"
    )
    for spec in SOURCES:
        name = spec["name"]
        if only and name not in only:
            continue
        if name in skip:
            continue
        rec = ctx.src(name)
        # OK with 0 rows = cut short (e.g. budget) -> retry instead of skipping
        if rec.get("status") == "OK" and rec.get("rows", 0) > 0 and not args.force:
            print(f"== {name}: already OK ({rec.get('rows', 0)} rows), skipping")
            continue
        print(f"== {name} ({spec['handler']}) ...", flush=True)
        t0 = time.time()
        try:
            HANDLERS[spec["handler"]](ctx, spec)
        except Exception as err:  # noqa: BLE001 - one source must never kill the run
            import traceback

            rec = ctx.src(name)
            rec["status"] = "ERROR"
            rec["notes"] = f"{type(err).__name__}: {err}"[:300]
            traceback.print_exc()
            print(f"   ERROR: {err}", file=sys.stderr)
        rec = ctx.src(name)
        print(
            f"   -> {rec.get('status')} rows={rec.get('rows', 0)} "
            f"langs={len(rec.get('langs', {}))} ({time.time() - t0:.0f}s)"
        )
        ctx.save_state()
    ctx.close()
    # reconcile state with what is actually on disk (rows files are the source of truth)
    for rf in ROWS_DIR.glob("*.jsonl"):
        name = rf.stem
        counts: dict[str, int] = {}
        total = 0
        with open(rf, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    lang = json.loads(line)["language"]
                except Exception:  # noqa: BLE001
                    continue
                counts[lang] = counts.get(lang, 0) + 1
                total += 1
        rec = ctx.state["sources"].setdefault(
            name,
            {"status": "PENDING", "rows": 0, "bytes": 0, "langs": {}, "archives": {}, "notes": ""},
        )
        rec["rows"] = total
        rec["langs"] = counts
        if total > 0 and rec.get("status") in ("PENDING", "ERROR"):
            rec["status"] = "OK"
    ctx.save_state()
    write_registry(ctx)
    print(f"registry written: {REGISTRY_PATH}")
    # summary
    per_lang: dict[str, int] = {}
    for name, rec in ctx.state["sources"].items():
        for lang, cnt in (rec.get("langs") or {}).items():
            per_lang[lang] = per_lang.get(lang, 0) + cnt
    print("per-language rows:", json.dumps({k: per_lang[k] for k in TARGET_LANGS if k in per_lang}))
    missing = [lang for lang in TARGET_LANGS if per_lang.get(lang, 0) == 0]
    print("missing languages:", missing)
    print(f"total disk: {ctx.disk_usage() / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
