"""Mask building + inpainting backends for the augmentation pipeline.

Pipeline: detected quads → dilated, feathered mask (or "erase-all" over every
quad) → inpainting backend fills the masked region with background.

Backends:
- :class:`TeleaBackend` — OpenCV Telea fast-marching inpainting. Default CPU
  fallback, always available (opencv-python-headless is a core dep).
- :class:`LaMaBackend` — LaMa (big-lama) via torch, lazy import; preferred on GPU.
- :class:`SDInpaintBackend` — placeholder for Stable-Diffusion-inpaint via
  diffusers (GPU); raises with instructions until wired up.
- IOPaint is supported through LaMaBackend(model_path=...) since IOPaint can
  serve LaMa.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from lr_model.augment.detect import Quad


def build_mask(
    shape: tuple[int, int, int] | tuple[int, int],
    quads: list[Quad],
    dilate: int = 6,
    feather: int = 9,
) -> np.ndarray:
    """Build a float32 mask (0..1) from quads: filled polys, dilated, feathered.

    ``feather`` is the Gaussian blur sigma applied to the hard mask so the
    inpainter blends smoothly at the border. ``dilate`` grows each quad so the
    glyph edges (and the halo around them) are fully erased.
    """
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for q in quads:
        pts = np.round(q.points).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        mask = cv2.dilate(mask, k, iterations=1)
    out = mask.astype(np.float32) / 255.0
    if feather > 0:
        ksize = int(feather) * 2 + 1
        out = cv2.GaussianBlur(out, (ksize, ksize), feather)
        out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return out


def build_erase_all_mask(
    shape: tuple[int, int, int] | tuple[int, int],
    quads: list[Quad],
    dilate: int = 6,
    feather: int = 9,
) -> np.ndarray:
    """'erase-all' mode (cf. Type-R): mask over *every* detected quad, so the
    inpainter never re-draws letter-like artifacts in unreplaced regions."""
    return build_mask(shape, quads, dilate=dilate, feather=feather)


@runtime_checkable
class InpaintBackend(Protocol):
    name: str

    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Return a copy of ``image_bgr`` with masked pixels (mask>0.5) filled in."""
        ...


class TeleaBackend:
    """OpenCV Telea inpainting — default CPU backend (no optional deps)."""

    name = "telea"

    def __init__(self, radius: int = 4) -> None:
        self.radius = radius

    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        m8 = (mask > 0.5).astype(np.uint8) * 255
        if not m8.any():
            return image_bgr.copy()
        return cv2.inpaint(image_bgr, m8, self.radius, cv2.INPAINT_TELEA)


class LaMaBackend:
    """LaMa (big-lama) inpainting via torch — lazy import, runs on CPU or GPU.

    Weights: pass ``model_path`` to a local checkpoint (e.g. downloaded from
    HF ``smartywu/big-lama``), otherwise torch.hub is used. IOPaint users can
    point ``model_path`` at IOPaint's bundled LaMa weights. License note:
    big-lama weights are research-only (trained on Places365) — see
    do not redistribute weights or commercial outputs.
    """

    name = "lama"

    def __init__(self, model_path: str | None = None, device: str | None = None) -> None:
        try:
            import torch  # lazy
        except Exception as e:
            raise RuntimeError(
                "LaMaBackend requires torch (install the 'ml' extra). "
                "Use inpainter='telea' on CPU-only machines."
            ) from e
        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        if model_path is None:
            self._model = torch.hub.load("advimman/lama", "big_lama", pretrained=True)
        else:
            self._model = torch.jit.load(model_path, map_location=device)
        self._model.to(device).eval()

    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        torch = self._torch
        img = torch.from_numpy(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        img = img.float() / 255.0 * 2.0 - 1.0
        m = torch.from_numpy(mask).unsqueeze(0).float()
        batch = {"image": img.unsqueeze(0).to(self.device), "mask": m.unsqueeze(0).to(self.device)}
        with torch.no_grad():
            out = self._model(batch)["image"][0]
        out = (out.permute(1, 2, 0).cpu().numpy() + 1.0) / 2.0
        return cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32), cv2.COLOR_RGB2BGR)


class SDInpaintBackend:
    """Placeholder for Stable Diffusion inpainting via ``diffusers`` (GPU).

    Intended wiring (next iteration, GPU box):
        pipe = DiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-inpainting", torch_dtype=torch.float16
        ).to("cuda")
        out = pipe(prompt="", image=img, mask_image=mask).images[0]
    License: CreativeML OpenRAIL-M (runwayml card) — use-restrictions apply.
    """

    name = "sd-inpaint"

    def __init__(self, model: str = "runwayml/stable-diffusion-inpainting", **kwargs) -> None:
        self.model = model
        self.kwargs = kwargs

    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "SDInpaintBackend is a placeholder — wire diffusers on the GPU box "
            f"(model={self.model!r}); use inpainter='telea' (CPU) or 'lama' (torch)."
        )


def estimate_background(img_bgr: np.ndarray, stroke: int | None = None) -> np.ndarray:
    """Paper/background estimate with the text strokes removed (no inpainting).

    Inpainting needs surrounding context; on line/word crops the text quad is
    the whole image, so there is nothing to inpaint from. Grey-level
    morphology removes thin strokes instead: dilation (max filter) erases dark
    ink on light paper, erosion erases light text on dark background; a median
    blur then smooths the block artefacts while keeping paper shading.
    """
    h, w = img_bgr.shape[:2]
    k = stroke or max(7, (min(h, w) // 6) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark_ink = float(np.median(gray)) >= float(gray.mean())  # paper dominates and is light
    bg = cv2.dilate(img_bgr, kernel) if dark_ink else cv2.erode(img_bgr, kernel)
    return cv2.medianBlur(bg, min(k | 1, 255))


def get_inpainter(name: str = "telea", **kwargs) -> InpaintBackend:
    """Factory: telea (CPU default) | lama | sd-inpaint."""
    if name == "telea":
        return TeleaBackend(**kwargs)
    if name in {"lama", "iopaint"}:
        return LaMaBackend(**kwargs)
    if name == "sd-inpaint":
        return SDInpaintBackend(**kwargs)
    raise ValueError(f"unknown inpaint backend: {name!r} (expected telea|lama|iopaint|sd-inpaint)")
