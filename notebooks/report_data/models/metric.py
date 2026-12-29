"""Metric-learning language classifier: embedding + cosine (ArcFace-style) prototypes.

``MetricNet`` = backbone -> projection -> L2-normalised embedding (``embed``);
``forward`` returns scaled cosine similarities to one learnable prototype per
language, so it is a drop-in classifier for training/eval code that expects
logits. Trained by :mod:`lr_model.train.train_metric` with an additive angular
margin on the true class plus a supervised-contrastive term whose positives are
preferentially *the same language from a different source* - pushing the
embedding to ignore dataset identity (scanner, paper, resolution).

Backbones: any timm model name (default PP-HGNetV2-B4), or ``donut`` - the Swin
encoder of Donut (``naver-clova-ix/donut-base``), pre-trained to *read* text in
synthetic documents (en/zh/ja/ko), i.e. an OCR-pretrained visual encoder, or
``simple_cnn`` - the conv stack of model A trained from scratch, or ``line_cnn`` - a
whole text line read as a sequence (needs ``data.line_size``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DonutEncoder(nn.Module):
    """Donut Swin encoder -> mean-pooled feature vector."""

    def __init__(self, name: str = "naver-clova-ix/donut-base", pretrained: bool = True):
        super().__init__()
        from transformers import DonutSwinModel, VisionEncoderDecoderConfig

        if pretrained:
            from transformers import VisionEncoderDecoderModel

            self.enc = VisionEncoderDecoderModel.from_pretrained(name).encoder
        else:  # architecture only (weights come from a checkpoint)
            self.enc = DonutSwinModel(VisionEncoderDecoderConfig.from_pretrained(name).encoder)
        self.num_features = self.enc.num_features

    def forward(self, x):
        return self.enc(pixel_values=x).last_hidden_state.mean(1)


def build_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Feature extractor (no classifier) and its output width."""
    if name == "donut":
        enc = DonutEncoder(pretrained=pretrained)
        return enc, enc.num_features
    if name == "line_cnn":  # whole text line read as a sequence (lr_model.models.line_cnn)
        from lr_model.models.line_cnn import LineCNN

        net = LineCNN()
        return net, net.num_features
    if name == "line_cnn_v2":  # colour-invariant SE-dilated line reader + attentive stats pooling
        from lr_model.models.line_cnn import LineCNNv2

        net = LineCNNv2()
        return net, net.num_features
    if name == "line_crnn":  # colour-invariant CNN + 2-layer BiGRU + attentive stats pooling
        from lr_model.models.line_cnn import LineCRNN

        net = LineCRNN()
        return net, net.num_features
    if name == "line_rescrnn":  # deep 2D ResNet stem + 2-layer BiGRU + robust L1 ink features
        from lr_model.models.line_cnn import LineResCRNN

        net = LineResCRNN()
        return net, net.num_features
    if name == "line_rescrnn_v2":  # wider LineResCRNN (width=320) + 4-head attentive stats pooling
        from lr_model.models.line_cnn import LineResCRNN

        net = LineResCRNN(width=320, rnn_hidden=160, num_heads=4)
        return net, net.num_features
    if name == "line_rescrnn_small":  # compact depthwise-separable CRNN (~0.85M backbone) for KD
        from lr_model.models.line_cnn import LineResCRNNSmall

        net = LineResCRNNSmall()
        return net, net.num_features
    if name == "simple_cnn":  # model A's conv stack, from scratch (no pretraining exists)
        from lr_model.models.baseline_cnn import BaselineCNN

        cnn = BaselineCNN(num_classes=1)
        return nn.Sequential(cnn.features, cnn.pool, nn.Flatten()), cnn.head.in_features
    import timm

    net = timm.create_model(name, pretrained=pretrained, num_classes=0)
    return net, net.num_features


class MetricNet(nn.Module):
    """Backbone + projection + cosine prototype classifier."""

    def __init__(
        self,
        num_classes: int,
        backbone: str = "hgnetv2_b4.ssld_stage2_ft_in1k",
        pretrained: bool = True,
        emb_dim: int = 128,
        scale: float = 30.0,
    ) -> None:
        super().__init__()
        self.backbone, width = build_backbone(backbone, pretrained)
        self.proj = nn.Sequential(nn.Linear(width, 512), nn.GELU(), nn.Linear(512, emb_dim))
        self.prototypes = nn.Parameter(torch.randn(num_classes, emb_dim) * 0.01)
        self.scale = scale

    def embed(self, x):
        """L2-normalised embedding."""
        return F.normalize(self.proj(self.backbone(x).float()), dim=1)

    def cosine(self, z):
        """Cosine similarity of embeddings ``z`` to every language prototype."""
        return z @ F.normalize(self.prototypes, dim=1).t()

    def forward(self, x):
        return self.scale * self.cosine(self.embed(x))


def arcface_logits(cos, y, margin: float = 0.2, scale: float = 30.0):
    """Additive angular margin on the target class: s * cos(theta_y + m).

    Past theta = pi - m, cos(theta + m) rises again, so a margin would reward an
    embedding that points away from every prototype and the whole batch can
    collapse there; beyond that point the target is cos(theta) - m sin(m), which
    keeps falling (the usual ArcFace guard)."""
    import math

    theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
    target = torch.where(
        theta + margin < math.pi, torch.cos(theta + margin), cos - margin * math.sin(margin)
    )
    onehot = F.one_hot(y, cos.shape[1]).bool()
    return scale * torch.where(onehot, target, cos)


def cross_source_supcon(z, y, src, temperature: float = 0.1):
    """Supervised contrastive loss; positives = same language, other source if any.

    For an anchor whose language appears in the batch from another source, only
    those cross-source samples count as positives; otherwise all same-language
    samples do (single-source languages).
    """
    n = z.shape[0]
    sim = z @ z.t() / temperature
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    same = (y[:, None] == y[None, :]) & ~eye
    xsrc = same & (src[:, None] != src[None, :])
    pos = torch.where(xsrc.any(1, keepdim=True), xsrc, same)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has_pos = pos.any(1)
    if not has_pos.any():
        return z.sum() * 0.0
    mean_pos = (log_prob * pos).sum(1)[has_pos] / pos.sum(1)[has_pos]
    return -mean_pos.mean()
