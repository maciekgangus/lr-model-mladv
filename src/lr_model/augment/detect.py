"""Text detection backends for the augmentation pipeline.

A detection backend takes a BGR image and returns a list of :class:`Quad`
text regions. Two backends are provided:

- :class:`PaddleOCRBackend` — PP-OCRv5 ``text_detection`` via ``paddleocr``
  (lazy import; only used when paddle is installed, i.e. on the GPU box).
- :class:`MockBackend` — connected-component-ish boxes via cv2 thresholding +
  morphology. Deterministic, CPU-only, no optional deps; used in tests and as
  the automatic fallback when paddle is absent.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import cv2
import numpy as np


@dataclass
class Quad:
    """A detected text region: 4-point polygon plus optional recognized text."""

    points: np.ndarray  # (4, 2) float32; will be normalized to TL, TR, BR, BL
    text: str | None = None
    score: float = 1.0

    def __post_init__(self) -> None:
        self.points = order_corners(np.asarray(self.points, dtype=np.float32).reshape(4, 2))

    @property
    def area(self) -> float:
        return float(cv2.contourArea(self.points))

    @property
    def width(self) -> float:
        top = _dist(self.points[0], self.points[1])
        bot = _dist(self.points[2], self.points[3])
        return float(max(top, bot))

    @property
    def height(self) -> float:
        left = _dist(self.points[0], self.points[3])
        right = _dist(self.points[1], self.points[2])
        return float(max(left, right))

    def to_list(self) -> list[list[float]]:
        return self.points.tolist()


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(*(a - b)))


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (works for near-rectangular quads)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmax(d))]
    bl = pts[int(np.argmin(d))]
    return np.stack([tl, tr, br, bl]).astype(np.float32)


@runtime_checkable
class DetectionBackend(Protocol):
    name: str

    def detect(self, image_bgr: np.ndarray) -> list[Quad]:
        """Return detected text quads, sorted top-to-bottom."""
        ...


def paddleocr_available() -> bool:
    """True when paddleocr (and therefore paddle) is importable."""
    try:
        importlib.import_module("paddleocr")
        return True
    except Exception:
        return False


class PaddleOCRBackend:
    """PP-OCRv5 text detection via paddleocr.

    Lazy: importing this module never requires paddle. Construction raises a
    clear error when paddleocr is missing. Handles both the PaddleOCR 3.x
    ``predict()`` API (dicts with ``dt_polys`` / ``rec_texts``) and the legacy
    2.x ``ocr()`` API (lists of ``[box, (text, score)]``).
    """

    name = "paddleocr"

    def __init__(self, lang: str = "en", **kwargs) -> None:
        if not paddleocr_available():
            raise RuntimeError(
                "PaddleOCRBackend requires paddleocr + paddlepaddle "
                "(install the 'ml' extra on the GPU machine). "
                "Use detector='mock' on CPU-only machines."
            )
        from paddleocr import PaddleOCR  # lazy import

        kwargs.setdefault("use_textline_orientation", True)
        # paddle 3.x CPU: the oneDNN executor cannot run PP-OCRv5 graphs
        # ("ConvertPirAttribute2RuntimeAttribute not support") -> plain CPU kernels
        kwargs.setdefault("enable_mkldnn", False)
        # doc orientation/unwarping (UVDoc) re-maps pixels: polygons would no
        # longer match the input image and recognition degrades on lines
        kwargs.setdefault("use_doc_orientation_classify", False)
        kwargs.setdefault("use_doc_unwarping", False)
        self._ocr = PaddleOCR(lang=lang, **kwargs)

    def detect(self, image_bgr: np.ndarray) -> list[Quad]:
        quads: list[Quad] = []
        try:
            results = self._ocr.predict(image_bgr)  # PaddleOCR 3.x
        except AttributeError:
            results = self._ocr.ocr(image_bgr, cls=False)  # PaddleOCR 2.x
        for item in results or []:
            if isinstance(item, dict):  # 3.x
                # values may be numpy arrays: never use them in a boolean context
                polys = item.get("dt_polys")
                polys = [] if polys is None else list(polys)
                texts = item.get("rec_texts")
                texts = [None] * len(polys) if texts is None else list(texts)
                scores = item.get("rec_scores")
                scores = [1.0] * len(polys) if scores is None else list(scores)
                for poly, text, score in zip(polys, texts, scores):
                    quads.append(Quad(np.asarray(poly, dtype=np.float32), text, float(score)))
            else:  # 2.x: [[box, (text, score)], ...] or None
                for line in item or []:
                    box, (text, score) = line
                    quads.append(Quad(np.asarray(box, dtype=np.float32), text, float(score)))
        quads.sort(key=lambda q: float(q.points[:, 1].mean()))
        return quads


class MockBackend:
    """Connected-component-ish detector built on cv2 thresholding.

    Assumes dark text on a lighter background (typical for scans/notes); set
    ``invert=True`` for light-on-dark. Morphological closing merges glyphs of
    a line into one component, whose min-area rect becomes the quad.
    Deterministic — suitable for tests and CPU fallback.
    """

    name = "mock"

    def __init__(
        self,
        min_area: int = 150,
        max_area_frac: float = 0.6,
        blur: int = 3,
        close_kernel: tuple[int, int] = (15, 5),
        invert: bool = False,
    ) -> None:
        self.min_area = min_area
        self.max_area_frac = max_area_frac
        self.blur = blur
        self.close_kernel = close_kernel
        self.invert = invert

    def detect(self, image_bgr: np.ndarray) -> list[Quad]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if self.blur > 1:
            gray = cv2.GaussianBlur(gray, (self.blur, self.blur), 0)
        flags = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        if self.invert:
            flags = cv2.THRESH_BINARY + cv2.THRESH_OTSU
        _, bw = cv2.threshold(gray, 0, 255, flags)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self.close_kernel)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        quads: list[Quad] = []
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < self.min_area or area > self.max_area_frac * h * w:
                continue
            box = cv2.boxPoints(cv2.minAreaRect(c))
            quads.append(Quad(box))
        quads.sort(key=lambda q: float(q.points[:, 1].mean()))
        return quads


class PaddleDetBackend:
    """Detection-only PP-OCRv5 (``paddleocr.TextDetection``), no recognition.

    The augmentation only needs the quads; the full PaddleOCR pipeline also
    recognises every line (+ orientation models) and is ~100x slower on CPU
    (~40 s vs ~0.4 s per page). ``Quad.text`` stays None.
    """

    name = "paddledet"

    def __init__(self, model_name: str = "PP-OCRv5_mobile_det", **kwargs) -> None:
        if not paddleocr_available():
            raise RuntimeError("PaddleDetBackend requires paddleocr + paddlepaddle")
        from paddleocr import TextDetection  # lazy import

        kwargs.setdefault("enable_mkldnn", False)  # see PaddleOCRBackend
        self._det = TextDetection(model_name=model_name, **kwargs)

    def detect(self, image_bgr: np.ndarray) -> list[Quad]:
        quads: list[Quad] = []
        for item in self._det.predict(image_bgr) or []:
            polys = item.get("dt_polys")
            scores = item.get("dt_scores")
            polys = [] if polys is None else list(polys)
            scores = [1.0] * len(polys) if scores is None else list(scores)
            for poly, score in zip(polys, scores):
                pts = np.asarray(poly, dtype=np.float32)
                if pts.shape == (4, 2):
                    quads.append(Quad(pts, None, float(score)))
        quads.sort(key=lambda q: float(q.points[:, 1].mean()))
        return quads


def get_detector(name: str = "auto", **kwargs) -> DetectionBackend:
    """Factory. ``auto`` picks paddledet when installed, else the mock backend."""
    if name == "auto":
        name = "paddledet" if paddleocr_available() else "mock"
    if name == "paddleocr":
        return PaddleOCRBackend(**kwargs)
    if name == "paddledet":
        return PaddleDetBackend(**kwargs)
    if name == "mock":
        return MockBackend(**kwargs)
    raise ValueError(f"unknown detector backend: {name!r} (expected auto|paddledet|paddleocr|mock)")
