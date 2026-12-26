import torch
from torch import nn


class Table7CBAM(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(nn.Conv2d(c, c // reduction, 1, bias=False), nn.ReLU(),
                                 nn.Conv2d(c // reduction, c, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        avg, peak = self.mlp(torch.cat((self.avg(x), self.max(x)), 0)).chunk(2, 0)
        z = x * torch.sigmoid(avg + peak)
        desc = torch.cat((z.mean(1, keepdim=True), z.amax(1, keepdim=True)), 1)
        return z * torch.sigmoid(self.spatial(desc))


def register_cbam():
    from ultralytics.nn import tasks
    tasks.Table7CBAM = Table7CBAM
