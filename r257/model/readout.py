"""Evaluation-only EMA and the two standard single-view feature readouts."""

import copy

import torch
from torch import nn

from .encoder import normalization_operations


class EMABackbone(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self._normalizations = normalization_operations(backbone)
        self.eval()

    @classmethod
    def from_live(cls, backbone):
        return cls(copy.deepcopy(backbone))

    @torch.no_grad()
    def update(self, live, tau):
        torch._foreach_lerp_(list(self.backbone.parameters()), list(live.parameters()), 1.0 - tau)
        for normalize in self._normalizations:
            normalize()

    def maps(self, images):
        return self.backbone.maps(images, allow_drop_path=False)

    def forward(self, images):
        _, stage4 = self.maps(images)
        return self.backbone.pool(stage4)


class Readout(nn.Module):
    """Produce 688D or 1024D features from normalized NCHW images."""

    def __init__(self, backbone, width=1024):
        super().__init__()
        if width not in (688, 1024):
            raise ValueError("r257 readouts support 688 or 1024 dimensions")
        self.backbone = backbone
        self.width = width
        edges = torch.arange(129) * 208 // 128
        self.register_buffer("first", edges[:-1], persistent=False)
        self.register_buffer("last", edges[1:] - 1, persistent=False)

    def forward(self, images):
        stage3, stage4 = self.backbone.maps(images, allow_drop_path=False)
        pooled = self.backbone.pool(stage4).float()
        if self.width == 688:
            return pooled
        mean = stage3.float().mean((-2, -1))
        std = stage3.float().std((-2, -1), correction=0)
        binned = (std.index_select(1, self.first) + std.index_select(1, self.last)) * 0.5
        return torch.cat((pooled, mean, binned), dim=1)
