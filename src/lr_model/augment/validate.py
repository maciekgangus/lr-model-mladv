"""Validation of augmented outputs.

Two levels:
1. structural (always available, CPU): image size preserved, render-mask
   coverage of each target quad (fraction of quad area covered by rendered
   pixels), minimum rendered pixel count;
2. OCR round-trip (only when paddleocr is installed): crop each quad from the
   augmented image, recognize it with PaddleOCR, compute CER / word accuracy
   against the intended ``new_text``. Skipped gracefully on CPU-only boxes.

CLI:
    uv run python -m lr_model.augment.validate --out experiments/augmentation-examples
Writes ``<out>/validation.jsonl`` and prints pass-rate summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from lr_model.augment.detect import Quad, paddleocr_available


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    ref = ref.strip()
    if not ref:
        return 0.0 if not hyp.strip() else 1.0
    return levenshtein(ref, hyp) / len(ref)


def word_accuracy(ref: str, hyp: str) -> float:
    rw, hw = ref.split(), hyp.split()
    if not rw:
        return 1.0 if not hw else 0.0
    correct = sum(1 for a, b in zip(rw, hw) if a == b)
    return correct / max(len(rw), len(hw))


class _OCREngine:
    """Lazy PaddleOCR recognizer wrapper (None when paddle is absent)."""

    def __init__(self) -> None:
        self._ocr = None
        self.available = paddleocr_available()
        if self.available:
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(
                use_textline_orientation=False,
                enable_mkldnn=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
            )

    def recognize(self, image_bgr: np.ndarray) -> str:
        if not self.available or self._ocr is None:
            return ""
        result = self._ocr.predict(image_bgr)
        texts: list[str] = []
        for item in result or []:
            if isinstance(item, dict):
                texts.extend(item.get("rec_texts") or [])
            else:
                for line in item or []:
                    texts.append(line[1][0])
        return " ".join(texts)


def quad_coverage(mask: np.ndarray, quad: Quad) -> tuple[float, int]:
    """(coverage_ratio, n_rendered_pixels) of rendered pixels inside the quad."""
    h, w = mask.shape[:2]
    inside = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(inside, [np.round(quad.points).astype(np.int32)], 255)
    n_inside = int((inside > 0).sum())
    if n_inside == 0:
        return 0.0, 0
    rendered = (mask > 10) & (inside > 0)
    return float(rendered.sum()) / n_inside, int(rendered.sum())


def validate_record(rec: dict, ocr: _OCREngine | None = None) -> dict:
    """Validate one metadata record; returns a result dict with per-check flags."""
    out = {
        "source_image": rec.get("source_image"),
        "quad_index": rec.get("quad_index"),
        "status": rec.get("status"),
        "checks": {},
    }
    if rec.get("status") != "ok":
        out["passed"] = False
        return out
    checks = out["checks"]
    orig = cv2.imread(rec["source_image"]) if rec.get("source_image") else None
    aug = cv2.imread(rec["out_image"]) if rec.get("out_image") else None
    checks["size_preserved"] = bool(
        orig is not None and aug is not None and orig.shape == aug.shape
    )
    mask = cv2.imread(rec["mask_image"], cv2.IMREAD_GRAYSCALE) if rec.get("mask_image") else None
    if mask is not None and aug is not None and mask.shape == aug.shape[:2]:
        cov, n_px = quad_coverage(mask, Quad(np.asarray(rec["quad"], dtype=np.float32)))
        checks["mask_coverage"] = round(cov, 4)
        checks["coverage_ok"] = 0.02 <= cov <= 1.0
        checks["render_pixels"] = n_px
        checks["render_ok"] = n_px >= 30
    else:
        checks["coverage_ok"] = False
        checks["render_ok"] = False
    if ocr is not None and ocr.available and aug is not None:
        x0, y0 = np.asarray(rec["quad"])[:, 0].min(), np.asarray(rec["quad"])[:, 1].min()
        x1, y1 = np.asarray(rec["quad"])[:, 0].max(), np.asarray(rec["quad"])[:, 1].max()
        pad = 6
        crop = aug[max(0, int(y0) - pad) : int(y1) + pad, max(0, int(x0) - pad) : int(x1) + pad]
        hyp = ocr.recognize(crop) if crop.size else ""
        c = cer(rec.get("new_text") or "", hyp)
        checks["ocr"] = {
            "available": True,
            "cer": round(c, 4),
            "word_acc": round(word_accuracy(rec.get("new_text") or "", hyp), 4),
            "recognized": hyp,
        }
    else:
        checks["ocr"] = {"available": False, "skipped": "paddleocr not installed"}
    out["passed"] = bool(
        checks.get("size_preserved") and checks.get("coverage_ok") and checks.get("render_ok")
    )
    return out


def validate_dir(out_dir: str | Path, use_ocr: bool = True) -> dict:
    """Validate every record in ``<out_dir>/metadata.jsonl``; write
    ``<out_dir>/validation.jsonl``; return a summary dict with pass rates."""
    out_dir = Path(out_dir)
    meta = out_dir / "metadata.jsonl"
    if not meta.is_file():
        raise FileNotFoundError(f"{meta} not found — run the pipeline first")
    ocr = _OCREngine() if use_ocr else None
    results = []
    with meta.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            results.append(validate_record(json.loads(line), ocr))
    with (out_dir / "validation.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    ok = [r for r in results if r.get("status") == "ok"]
    passed = [r for r in ok if r.get("passed")]
    summary = {
        "out": str(out_dir),
        "records": len(results),
        "ok_records": len(ok),
        "passed": len(passed),
        "pass_rate": round(len(passed) / len(ok), 4) if ok else None,
        "size_preserved_rate": round(
            sum(1 for r in ok if r["checks"].get("size_preserved")) / len(ok), 4
        )
        if ok
        else None,
        "coverage_ok_rate": round(sum(1 for r in ok if r["checks"].get("coverage_ok")) / len(ok), 4)
        if ok
        else None,
        "render_ok_rate": round(sum(1 for r in ok if r["checks"].get("render_ok")) / len(ok), 4)
        if ok
        else None,
        "ocr_available": bool(ocr and ocr.available),
    }
    if summary["ocr_available"]:
        cers = [
            r["checks"]["ocr"]["cer"] for r in ok if r["checks"].get("ocr", {}).get("available")
        ]
        if cers:
            summary["ocr_cer_mean"] = round(float(np.mean(cers)), 4)
    return summary


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Validate augmented outputs.")
    p.add_argument("--out", default="experiments/augmentation-examples")
    p.add_argument(
        "--no-ocr", action="store_true", help="skip OCR round-trip even if paddle exists"
    )
    args = p.parse_args(argv)
    summary = validate_dir(args.out, use_ocr=not args.no_ocr)
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    main()
