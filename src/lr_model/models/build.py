"""Model factory — dispatches on config ``model.name``.

Torch models: ``baseline_cnn`` (depthwise choinka), ``mobilevit`` /
``efficientformer`` (timm). The paddle variant (``paddle_backbone``) is
paddle-native and trained by ``lr_model.train.train_paddle`` — here we only
validate the name and return a marker.
"""

from __future__ import annotations

TORCH_MODELS = ("baseline_cnn", "mobilevit", "efficientformer")


def build_model(cfg: dict):
    """Build a torch model from a config dict: {"name", "num_classes", ...}."""
    name = cfg.get("name", "baseline_cnn")
    if name == "baseline_cnn":
        from lr_model.models.baseline_cnn import BaselineCNN

        return BaselineCNN(
            num_classes=cfg.get("num_classes", 30),
            width_mult=cfg.get("width_mult", 1.0),
            dropout=cfg.get("dropout", 0.3),
        )
    if name in ("mobilevit", "efficientformer"):
        try:
            import timm
        except ImportError as e:  # pragma: no cover - depends on environment
            raise ImportError("timm is required for this model — 'uv sync --extra ml'") from e
        timm_name = {
            "mobilevit": "mobilevitv2_100",
            "efficientformer": "efficientformer_l1",
        }[name]
        return timm.create_model(
            timm_name,
            pretrained=cfg.get("pretrained", True),
            num_classes=cfg.get("num_classes", 30),
        )
    raise ValueError(f"unknown model '{name}'; available: {TORCH_MODELS}")
