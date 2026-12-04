"""The 12-view coverage72 policy used for r257 multiview evaluation."""

import torch
from torch import nn
from torch.nn import functional as F

from ..model import Readout


class CoverageReadout(nn.Module):
    """Use a shared EMA encoder and normalize each feature block before pooling views."""

    def __init__(self, backbone):
        super().__init__()
        self.readout = Readout(backbone, 1024)
        self.register_buffer("weights", torch.tensor([0.25, 0.25] + [0.05] * 10).view(12, 1, 1))

    def forward(self, image):
        views = [image, image.flip((-1,))]
        for y, x in ((12, 12), (0, 0), (0, 24), (24, 0), (24, 24)):
            crop = image[:, :, y : y + 72, x : x + 72]
            crop = F.interpolate(crop, size=(96, 96), mode="bilinear", align_corners=False)
            views.extend((crop, crop.flip((-1,))))
        raw = self.readout(torch.cat(views)).reshape(12, -1, 1024)
        pooled, means, stds = raw.split((688, 208, 128), dim=-1)
        return torch.cat(
            [
                (F.normalize(block, dim=-1) * self.weights).sum(0)
                for block in (pooled, means, stds.log1p())
            ],
            dim=-1,
        )
