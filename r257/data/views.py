"""The two-global, six-local r257 training pipeline."""

import torch

from .masking import hole_rectangles, paired_local_boxes
from .photometry import Photometry, blended_pixels
from .render import render_group, render_locals
from .sampling import primary_parameters, secondary_parameters


class Views:
    """One rank's eight augmented views and Stage 4 correspondence metadata."""

    def __init__(self, config, pixels, device):
        if pixels.dtype != torch.uint8 or pixels.ndim != 4 or pixels.shape[1:] != (3, 96, 96):
            raise ValueError("Expected a uint8 image bank with shape [N, 3, 96, 96]")
        self.config = config
        self.device = torch.device(device)
        self.pixels = pixels.to(self.device).contiguous()
        self.photo = Photometry(self.device)

    @torch.no_grad()
    def __call__(self, ids, step, start=0):
        p, dev = self.config, self.device
        ids = torch.as_tensor(ids, dtype=torch.long, device=dev)
        end = start + len(ids)
        if not 0 <= start < end <= p["batch_size"]:
            raise ValueError("Image shard outside logical batch")
        shard = slice(start, end)
        boxes, primary = primary_parameters(p, step, dev)
        active, rectangles, mask = hole_rectangles(boxes, p, step)
        boxes = paired_local_boxes(
            boxes[shard], rectangles[shard], active[shard], p["intervention"]["grid"]
        )
        primary = primary[shard]
        groups = []
        for first, last, size in ((0, 2, 96), (2, 8, 48)):
            enabled, secondary, logits = (
                x[shard] for x in secondary_parameters(p, step, dev, local=first == 2)
            )
            if first == 0:
                crops = render_group(self.pixels, ids, boxes[:, :2].int(), size)
            else:
                crops = render_locals(self.pixels, ids, boxes[:, 2:])
            pixels = blended_pixels(
                self.photo,
                crops,
                primary[:, first:last],
                secondary,
                enabled,
                logits,
                p["augmentation"]["sub_photo_temperature"],
            )
            normalized = (pixels / 255 - self.photo.mean) / self.photo.std
            groups.append(
                normalized.reshape(len(ids), last - first, 3, size, size)
                .transpose(0, 1)
                .contiguous()
            )
        global_views, local_views = groups
        return (
            global_views,
            local_views,
            boxes.transpose(0, 1).contiguous(),
            mask[:, shard].contiguous(),
        )
