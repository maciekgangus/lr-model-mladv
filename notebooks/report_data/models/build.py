"""Model factory — dispatches on config ``model.name``.

Torch models (all wrapped in :class:`Normalized`, which takes uint8 images
(or float in [0, 255]) and applies ImageNet mean/std on the device):

* ``baseline_cnn`` — model A, depthwise "choinka" CNN (from scratch),
* ``hgnetv2`` — model B stand-in: PP-HGNetV2 (the backbone family of
  PaddleOCR PP-OCRv5 detection) from timm, ImageNet-SSLD pretrained,
* ``metric`` — embedding + cosine prototypes (:mod:`lr_model.models.metric`),
  trained with :mod:`lr_model.train.train_metric`; ``backbone`` = timm name or ``donut``,
* ``mobilevit`` — model C, light transformer (MobileViTv2, timm). EfficientFormer
  was dropped: timm's implementation has attention biases fixed to 224px input.
"""

from __future__ import annotations

TORCH_MODELS = ("baseline_cnn", "hgnetv2", "mobilevit", "metric")

TIMM_NAMES = {
    "hgnetv2": "hgnetv2_b4.ssld_stage2_ft_in1k",
    "mobilevit": "mobilevitv2_100.cvnets_in1k",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _normalized_cls():
    import torch
    import torch.nn as nn

    class Normalized(nn.Module):
        """uint8 (or float in [0, 255]) NCHW -> ImageNet-normalised -> wrapped net."""

        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net
            self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255)
            self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255)

        def forward(self, x):
            if not x.is_floating_point():
                x = x.float()
            return self.net((x - self.mean) / self.std)

    return Normalized


def build_model(cfg: dict):
    """Build a torch model from a config dict: {"name", "num_classes", ...}."""
    name = cfg.get("name", "baseline_cnn")
    if name not in TORCH_MODELS:
        raise ValueError(f"unknown model '{name}'; available: {TORCH_MODELS}")
    num_classes = cfg.get("num_classes", 30)
    if name == "baseline_cnn":
        from lr_model.models.baseline_cnn import BaselineCNN

        net = BaselineCNN(
            num_classes=num_classes,
            width_mult=cfg.get("width_mult", 1.0),
            dropout=cfg.get("dropout", 0.3),
        )
    elif name == "metric":
        from lr_model.models.metric import MetricNet

        net = MetricNet(
            num_classes=num_classes,
            backbone=cfg.get("backbone", "hgnetv2_b4.ssld_stage2_ft_in1k"),
            pretrained=cfg.get("pretrained", True),
            emb_dim=cfg.get("emb_dim", 128),
            scale=cfg.get("scale", 30.0),
        )
    else:
        try:
            import timm
        except ImportError as e:  # pragma: no cover - depends on environment
            raise ImportError("timm is required for this model — 'uv sync --extra ml'") from e
        kwargs = {}
        if cfg.get("dropout") is not None:
            kwargs["drop_rate"] = cfg["dropout"]
        net = timm.create_model(
            cfg.get("timm_name", TIMM_NAMES[name]),
            pretrained=cfg.get("pretrained", True),
            num_classes=num_classes,
            **kwargs,
        )
    return _normalized_cls()(net)
