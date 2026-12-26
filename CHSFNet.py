from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Multiin(nn.Module):
    def __init__(self, out=1):
        super().__init__()
        self.out = out

    def forward(self, x):
        x1, x2 = x[:, :3, :, :], x[:, 3:, :, :]
        if self.out == 1:
            x = x1
        else:
            x = x2
        return x


class DynamicTanh(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(self.alpha * x) + self.beta


class _FeatureAlign(nn.Module):
    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.project = nn.Conv2d(c1, c2, 1, bias=False)

    def forward(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        x = self.project(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False) if x.shape[-2:] != size else x
