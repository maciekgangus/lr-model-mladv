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
