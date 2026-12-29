"""Line reader: a whole text line (B, 3, H, W) in, one feature vector (B, C) out.

A line's language is in its letter sequence, read along the width; its height
carries little beyond the glyph shapes. So a short 2-D stem turns the line into
a 1-D sequence (height H -> 1, width W -> W/2), and a stack of residual dilated
1-D convolutions reads along it: with dilations 1 to 32 each position sees
~130 positions (~260 px of a 48 px high line, several words), where the
square-image CNN sees about one letter. The sequence is pooled with weights the
model learns from where the text is, so padding and blank paper do not dilute
the vector.

Small on purpose (~0.3M parameters at width 160): a simple CNN, used as the
backbone of :class:`lr_model.models.metric.MetricNet`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn(cin: int, cout: int, stride=1, kernel=3, padding=1, groups=1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, padding, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Dilated1d(nn.Module):
    """Residual depthwise dilated conv along the sequence + pointwise channel mix."""

    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.depthwise = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation, groups=channels, bias=False
        )
        self.pointwise = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):
        return torch.relu(x + self.norm(self.pointwise(self.depthwise(x))))


class LineCNN(nn.Module):
    """(B, 3, height, W) text line -> (B, width) feature; ``num_features`` = width."""

    def __init__(self, width: int = 160, height: int = 48, dilations=(1, 2, 4, 8, 16, 32, 1)):
        super().__init__()
        if height % 8:
            raise ValueError(f"height must be a multiple of 8, got {height}")
        self.num_features = width
        self.stem = nn.Sequential(
            _conv_bn(3, 32, stride=2),  # H/2 x W/2
            _conv_bn(32, 64, stride=(2, 1)),  # H/4
            _conv_bn(64, width, stride=(2, 1)),  # H/8
            # what is left of the height becomes one row: a depthwise (H/8 x 1) conv
            nn.Conv2d(width, width, (height // 8, 1), groups=width, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*[Dilated1d(width, d) for d in dilations])
        self.where_text = nn.Conv1d(width, 1, 1)

    def forward(self, x):
        z = self.body(self.stem(x).mean(2))  # (B, C, W/2)
        w = torch.sigmoid(self.where_text(z))  # (B, 1, W/2): which positions hold text
        # +1 position's worth of plain mean, so a line the model finds no text in still has a vector
        return ((z * w).sum(2) + z.mean(2)) / (w.sum(2) + 1.0)


def _conv_gn(
    cin: int, cout: int, stride=1, kernel=3, padding=1, groups=1, gn_groups: int = 8
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, padding, groups=groups, bias=False),
        nn.GroupNorm(gn_groups, cout),
        nn.GELU(),
    )


class SEDilated1d(nn.Module):
    """Residual depthwise-dilated 1D conv + pointwise mix + Squeeze-and-Excitation (GroupNorm)."""

    def __init__(self, channels: int, dilation: int, gn_groups: int = 16, reduction: int = 4):
        super().__init__()
        self.depthwise = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation, groups=channels, bias=False
        )
        self.norm1 = nn.GroupNorm(gn_groups, channels)
        self.pointwise = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm2 = nn.GroupNorm(gn_groups, channels)
        mid = max(channels // reduction, 16)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, mid, 1),
            nn.GELU(),
            nn.Conv1d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.depthwise(x)))
        h = self.norm2(self.pointwise(h))
        h = h * self.se(h)
        return F.gelu(x + h)


class LineCNNv2(nn.Module):
    """Color-invariant lightweight line reader (1.04M backbone params at width=256).

    Converts RGB to two scanner/paper-invariant channels per line:
      1. per-line standardised luminance ``(g - mean) / std``,
      2. local high-pass ``(g - avg_pool(g, 15)) / std`` (ink vs local paper).
    Uses GroupNorm throughout (robust under domain shift) and Attentive Statistics
    Pooling (weighted mean + weighted std along the width -> ``2 * width`` features).
    """

    def __init__(
        self,
        width: int = 256,
        height: int = 48,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 1, 2),
    ):
        super().__init__()
        if height % 8:
            raise ValueError(f"height must be a multiple of 8, got {height}")
        self.num_features = width * 2
        self.stem = nn.Sequential(
            _conv_gn(2, 48, stride=2, gn_groups=8),  # H/2 x W/2
            _conv_gn(48, 96, stride=(2, 1), gn_groups=16),  # H/4 x W/2
            _conv_gn(96, 160, stride=(2, 1), gn_groups=16),  # H/8 x W/2
            nn.Conv2d(160, 160, (height // 8, 1), groups=160, bias=False),
            nn.Conv2d(160, width, 1, bias=False),
            nn.GroupNorm(16, width),
            nn.GELU(),
        )
        self.body = nn.Sequential(*[SEDilated1d(width, d) for d in dilations])
        self.attn = nn.Sequential(
            nn.Conv1d(width, width // 4, 1),
            nn.GELU(),
            nn.Conv1d(width // 4, 1, 1),
        )

    @staticmethod
    def _ink_features(x: torch.Tensor) -> torch.Tensor:
        g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        g_norm = (g - g.mean(dim=(2, 3), keepdim=True)) / (g.std(dim=(2, 3), keepdim=True) + 1e-4)
        hp = g - F.avg_pool2d(g, kernel_size=15, stride=1, padding=7, count_include_pad=False)
        hp_norm = hp / (hp.std(dim=(2, 3), keepdim=True) + 1e-4)
        return torch.cat([g_norm, hp_norm], dim=1)

    def forward_seq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(pooled_feature, seq_feature)`` where ``seq_feature`` is ``(B, C, W/2)``."""
        z = self.body(self.stem(self._ink_features(x)).mean(2))  # (B, C, W/2)
        w = torch.softmax(self.attn(z), dim=2)  # (B, 1, W/2)
        mean = (z * w).sum(dim=2)
        var = ((z - mean.unsqueeze(2)).pow(2) * w).sum(dim=2).clamp(min=1e-5)
        return torch.cat([mean, var.sqrt()], dim=1), z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(x)[0]


class LineCRNN(nn.Module):
    """Color-invariant lightweight CRNN line reader (1.24M backbone params).

    Uses the same 2-channel scanner/paper-invariant input as :class:`LineCNNv2`
    with horizontal stride 4 (``T = W / 4 = 192`` for 768 px lines, ideal for
    character-level CTC), 4 local ``SEDilated1d`` blocks, and a 2-layer
    bidirectional GRU that models cursive character sequences and n-grams
    across the full line before Attentive Statistics Pooling.
    """

    def __init__(
        self,
        width: int = 256,
        height: int = 48,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        rnn_hidden: int = 128,
        rnn_layers: int = 2,
        rnn_dropout: float = 0.1,
    ):
        super().__init__()
        if height % 8:
            raise ValueError(f"height must be a multiple of 8, got {height}")
        if rnn_hidden * 2 != width:
            raise ValueError(f"2 * rnn_hidden must equal width ({width}), got {rnn_hidden}")
        self.num_features = width * 2
        self.stem = nn.Sequential(
            _conv_gn(2, 48, stride=2, gn_groups=8),  # H/2 x W/2
            _conv_gn(48, 96, stride=2, gn_groups=16),  # H/4 x W/4
            _conv_gn(96, 160, stride=(2, 1), gn_groups=16),  # H/8 x W/4
            nn.Conv2d(160, 160, (height // 8, 1), groups=160, bias=False),
            nn.Conv2d(160, width, 1, bias=False),
            nn.GroupNorm(16, width),
            nn.GELU(),
        )
        self.body = nn.Sequential(*[SEDilated1d(width, d) for d in dilations])
        self.rnn = nn.GRU(
            width,
            rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=rnn_dropout if rnn_layers > 1 else 0.0,
        )
        self.rnn_norm = nn.LayerNorm(width)
        self.attn = nn.Sequential(
            nn.Conv1d(width, width // 4, 1),
            nn.GELU(),
            nn.Conv1d(width // 4, 1, 1),
        )

    def forward_seq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(pooled_feature, seq_feature)`` where ``seq_feature`` is ``(B, C, W/4)``."""
        z = self.body(self.stem(LineCNNv2._ink_features(x)).mean(2))  # (B, C, W/4)
        seq = z.transpose(1, 2)  # (B, T, C)
        rnn_out, _ = self.rnn(seq)
        z = self.rnn_norm(seq + rnn_out).transpose(1, 2)  # (B, C, T)
        w = torch.softmax(self.attn(z), dim=2)  # (B, 1, T)
        mean = (z * w).sum(dim=2)
        var = ((z - mean.unsqueeze(2)).pow(2) * w).sum(dim=2).clamp(min=1e-5)
        return torch.cat([mean, var.sqrt()], dim=1), z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(x)[0]


class ResBlock2d(nn.Module):
    """Lightweight 2-D residual block with GroupNorm + GELU (domain-shift robust)."""

    def __init__(self, cin: int, cout: int, stride=1, gn_groups: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(gn_groups, cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(gn_groups, cout), cout)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.GroupNorm(min(gn_groups, cout), cout),
            )
            if (stride != 1 or cin != cout)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class LineResCRNN(nn.Module):
    """6-block 2-D Residual CRNN line reader (3.32M backbone at width=256; 4.16M at width=320).

    Key improvements over :class:`LineCRNN`:
    1. **Robust L1 ink features**: normalises luminance and local high-pass by
       mean absolute deviation (L1) with outlier clamping ``[-4, 4]``, preventing
       isolated toner specks / salt-and-pepper dots from hijacking normalisation.
    2. **Deep 2-D Residual OCR stem** (6 residual blocks before collapsing height
       ``H/16 -> 1`` at horizontal stride 4, ``T = W / 4 = 192``), preserving fine
       vertical glyph shapes (e.g. ``a/e/o/c``, ``n/u/r``, ``t/f/l``) for strong
       character-level CTC supervision.
    3. **2-layer BiGRU** + Attentive Statistics Pooling over the full sequence.
    """

    def __init__(
        self,
        width: int = 256,
        height: int = 48,
        rnn_hidden: int = 128,
        rnn_layers: int = 2,
        rnn_dropout: float = 0.1,
        num_heads: int = 1,
    ):
        super().__init__()
        if height % 16:
            raise ValueError(f"height must be a multiple of 16, got {height}")
        if rnn_hidden * 2 != width:
            raise ValueError(f"2 * rnn_hidden must equal width ({width}), got {rnn_hidden}")
        if width % num_heads:
            raise ValueError(f"width ({width}) must be divisible by num_heads ({num_heads})")
        self.num_features = width * 2
        self.num_heads = num_heads
        self.stem = nn.Sequential(
            _conv_gn(2, 48, stride=2, gn_groups=8),  # H/2 x W/2 (24 x 384)
            ResBlock2d(48, 64, stride=1, gn_groups=16),
            ResBlock2d(64, 96, stride=2, gn_groups=16),  # H/4 x W/4 (12 x 192)
            ResBlock2d(96, 128, stride=1, gn_groups=16),
            ResBlock2d(128, 160, stride=(2, 1), gn_groups=16),  # H/8 x W/4 (6 x 192)
            ResBlock2d(160, 192, stride=1, gn_groups=16),
            ResBlock2d(192, width, stride=(2, 1), gn_groups=16),  # H/16 x W/4 (3 x 192)
            nn.Conv2d(width, width, (height // 16, 1), groups=width, bias=False),
            nn.Conv2d(width, width, 1, bias=False),
            nn.GroupNorm(16, width),
            nn.GELU(),
        )
        self.rnn = nn.GRU(
            width,
            rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=rnn_dropout if rnn_layers > 1 else 0.0,
        )
        self.rnn_norm = nn.LayerNorm(width)
        self.attn = nn.Sequential(
            nn.Conv1d(width, width // 4, 1),
            nn.GELU(),
            nn.Conv1d(width // 4, num_heads, 1),
        )

    @staticmethod
    def _ink_features_robust(x: torch.Tensor) -> torch.Tensor:
        g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        g_c = g - g.mean(dim=(2, 3), keepdim=True)
        g_scale = g_c.abs().mean(dim=(2, 3), keepdim=True) * 1.2533 + 1e-4
        g_norm = (g_c / g_scale).clamp(-4.0, 4.0)
        hp = g - F.avg_pool2d(g, kernel_size=15, stride=1, padding=7, count_include_pad=False)
        hp_scale = hp.abs().mean(dim=(2, 3), keepdim=True) * 1.2533 + 1e-4
        hp_norm = (hp / hp_scale).clamp(-4.0, 4.0)
        return torch.cat([g_norm, hp_norm], dim=1)

    def forward_seq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(pooled_feature, seq_feature)`` where ``seq_feature`` is ``(B, C, W/4)``."""
        z = self.stem(self._ink_features_robust(x)).mean(2)  # (B, C, W/4)
        seq = z.transpose(1, 2)  # (B, T, C)
        rnn_out, _ = self.rnn(seq)
        z = self.rnn_norm(seq + rnn_out).transpose(1, 2)  # (B, C, T)
        if self.num_heads == 1:
            w = torch.softmax(self.attn(z), dim=2)  # (B, 1, T)
            mean = (z * w).sum(dim=2)
            var = ((z - mean.unsqueeze(2)).pow(2) * w).sum(dim=2).clamp(min=1e-5)
            return torch.cat([mean, var.sqrt()], dim=1), z
        b, c, t = z.shape
        h = self.num_heads
        zh = z.view(b, h, c // h, t)
        w = torch.softmax(self.attn(z), dim=2).unsqueeze(2)  # (B, H, 1, T)
        mean = (zh * w).sum(dim=3)
        var = ((zh - mean.unsqueeze(3)).pow(2) * w).sum(dim=3).clamp(min=1e-5)
        return torch.cat([mean.reshape(b, c), var.sqrt().reshape(b, c)], dim=1), z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(x)[0]


class DSResBlock2d(nn.Module):
    """Depthwise-separable 2-D residual block (GroupNorm + GELU) for compact OCR stems."""

    def __init__(self, cin: int, cout: int, stride=1, gn_groups: int = 16):
        super().__init__()
        g2 = min(gn_groups, cout)
        self.dw1 = nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False)
        self.pw1 = nn.Conv2d(cin, cout, 1, bias=False)
        self.norm1 = nn.GroupNorm(g2, cout)
        self.dw2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, groups=cout, bias=False)
        self.pw2 = nn.Conv2d(cout, cout, 1, bias=False)
        self.norm2 = nn.GroupNorm(g2, cout)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.GroupNorm(g2, cout),
            )
            if (stride != 1 or cin != cout)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.pw1(self.dw1(x))))
        h = self.norm2(self.pw2(self.dw2(h)))
        return F.gelu(h + self.skip(x))


class LineResCRNNSmall(nn.Module):
    """Compact distilled CRNN (0.64M backbone / 0.91M total, 3.62 MB FP32).

    Keeps every key ingredient of :class:`LineResCRNN` v2 (robust L1 ink
    features, 6-block 2D residual OCR stem at stride 4, 2-layer BiGRU, and
    4-head Attentive Statistics Pooling) while replacing dense 3x3 convs with
    depthwise-separable residual blocks and narrowing width ``320 -> 192``.
    """

    def __init__(
        self,
        width: int = 192,
        height: int = 48,
        rnn_hidden: int = 96,
        rnn_layers: int = 2,
        rnn_dropout: float = 0.1,
        num_heads: int = 4,
    ):
        super().__init__()
        if height % 16:
            raise ValueError(f"height must be a multiple of 16, got {height}")
        if rnn_hidden * 2 != width:
            raise ValueError(f"2 * rnn_hidden must equal width ({width}), got {rnn_hidden}")
        if width % num_heads:
            raise ValueError(f"width ({width}) must be divisible by num_heads ({num_heads})")
        self.num_features = width * 2
        self.num_heads = num_heads
        self.stem = nn.Sequential(
            _conv_gn(2, 32, stride=2, gn_groups=8),  # H/2 x W/2 (24 x 384)
            DSResBlock2d(32, 48, stride=1, gn_groups=16),
            DSResBlock2d(48, 64, stride=2, gn_groups=16),  # H/4 x W/4 (12 x 192)
            DSResBlock2d(64, 96, stride=1, gn_groups=16),
            DSResBlock2d(96, 128, stride=(2, 1), gn_groups=16),  # H/8 x W/4 (6 x 192)
            DSResBlock2d(128, 160, stride=1, gn_groups=16),
            DSResBlock2d(160, width, stride=(2, 1), gn_groups=16),  # H/16 x W/4 (3 x 192)
            nn.Conv2d(width, width, (height // 16, 1), groups=width, bias=False),
            nn.Conv2d(width, width, 1, bias=False),
            nn.GroupNorm(16, width),
            nn.GELU(),
        )
        self.rnn = nn.GRU(
            width,
            rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=rnn_dropout if rnn_layers > 1 else 0.0,
        )
        self.rnn_norm = nn.LayerNorm(width)
        self.attn = nn.Sequential(
            nn.Conv1d(width, width // 4, 1),
            nn.GELU(),
            nn.Conv1d(width // 4, num_heads, 1),
        )

    def forward_seq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.stem(LineResCRNN._ink_features_robust(x)).mean(2)  # (B, C, W/4)
        seq = z.transpose(1, 2)  # (B, T, C)
        rnn_out, _ = self.rnn(seq)
        z = self.rnn_norm(seq + rnn_out).transpose(1, 2)  # (B, C, T)
        b, c, t = z.shape
        h = self.num_heads
        zh = z.view(b, h, c // h, t)
        w = torch.softmax(self.attn(z), dim=2).unsqueeze(2)
        mean = (zh * w).sum(dim=3)
        var = ((zh - mean.unsqueeze(3)).pow(2) * w).sum(dim=3).clamp(min=1e-5)
        return torch.cat([mean.reshape(b, c), var.sqrt().reshape(b, c)], dim=1), z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(x)[0]
