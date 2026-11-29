"""Baseline model A — depthwise-separable "choinka" CNN.

Channels grow (32 -> 64 -> 128 -> 256 -> 512) while spatial resolution
shrinks, then global average pooling + dropout + linear head. torch is
imported lazily: the module imports fine without the ``ml`` extra.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on environment
    torch = None
    nn = None
    _HAS_TORCH = False


def _dw_block(cin: int, cout: int, stride: int):
    """Depthwise-separable conv block: DWConv -> BN -> ReLU -> PWConv -> BN -> ReLU."""
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


if _HAS_TORCH:

    class BaselineCNN(nn.Module):
        """Depthwise-separable CNN with expanding channels ("choinka")."""

        def __init__(
            self,
            num_classes: int = 30,
            width_mult: float = 1.0,
            in_channels: int = 3,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            ch = [max(8, int(c * width_mult)) for c in (32, 64, 128, 256, 512)]
            layers = [_dw_block(in_channels, ch[0], stride=2)]
            for i in range(1, len(ch)):
                layers.append(_dw_block(ch[i - 1], ch[i], stride=2))
            self.features = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(ch[-1], num_classes)

        def forward(self, x):
            x = self.features(x)
            x = self.pool(x).flatten(1)
            x = self.dropout(x)
            return self.head(x)

else:

    class BaselineCNN:  # pragma: no cover - placeholder without torch
        def __init__(self, *args, **kwargs) -> None:
            raise ImportError(
                "torch is required for BaselineCNN — install the 'ml' extra on the GPU box"
            )
