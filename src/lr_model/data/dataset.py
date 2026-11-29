"""PyTorch dataset over a manifest split (torch imported lazily).

Without the ``ml`` extra installed, importing this module still works —
``ManifestDataset`` raises a clear ImportError only when instantiated.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from lr_model.data.build_manifest import PROCESSED_DIR, TARGET_LANGS

try:  # torch is in the 'ml' extra
    import torch
    from torch.utils.data import Dataset

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on environment
    torch = None
    Dataset = object  # type: ignore[assignment,misc]
    _HAS_TORCH = False


def label_map(langs: list[str] | None = None) -> dict[str, int]:
    langs = langs or TARGET_LANGS
    return {lang: i for i, lang in enumerate(langs)}


def require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "torch is required for lr_model.data.dataset — install the 'ml' extra: "
            "'uv sync --extra dev --extra ml' (on the GPU box)"
        )


class ManifestDataset(Dataset):  # type: ignore[misc]
    """Reads rows {"image", "language", ...} and yields (image_tensor, label).

    Images are resolved relative to ``data/processed`` (override with
    ``root``), converted BGR->RGB, resized to ``image_size``x``image_size``,
    normalized to [0,1] and returned as float32 CHW.
    """

    def __init__(
        self,
        rows: list[dict],
        root: str | Path = PROCESSED_DIR,
        image_size: int = 384,
        langs: list[str] | None = None,
    ) -> None:
        require_torch()
        self.rows = rows
        self.root = Path(root)
        self.image_size = image_size
        self.langs = label_map(langs)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img = cv2.imread(str(self.root / row["image"]))
        if img is None:
            # unreadable image -> black placeholder, keep training alive
            img = np.zeros((self.image_size, self.image_size, 3), np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size, self.image_size))
        arr = img.astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr.transpose(2, 0, 1))  # HWC -> CHW
        label = self.langs.get(row["language"], -1)
        return tensor, label


def load_split(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
