"""Render RGB views and apply their post-crop D4 orientations."""

import numpy as np
import torch
from PIL import Image

from ..geometry import orient_pixels


def _pillow_resize(source, ids, boxes, size):
    rendered = []
    for image, box in zip(ids.tolist(), boxes.tolist()):
        top, left, height, width, flip = box[:5]
        pixels = source[image, :, top : top + height, left : left + width].permute(1, 2, 0).numpy()
        crop = Image.fromarray(pixels).resize((size, size), Image.Resampling.BICUBIC)
        if flip:
            crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rendered.append(np.asarray(crop))
    return torch.from_numpy(np.stack(rendered)).permute(0, 3, 1, 2).contiguous()


def render_group(source, ids, boxes, size):
    ids = ids.repeat_interleave(boxes.shape[1])
    boxes = boxes.reshape(-1, 7)
    if source.is_cuda:
        from ._bicubic import resize
    else:
        resize = _pillow_resize
    return orient_pixels(resize(source, ids, boxes, size), boxes)


def _fractional_axis(origin, extent, size, source_size, flip=False):
    """Crop-limited antialiased bicubic weights for the CPU reference renderer."""
    source = torch.arange(source_size, dtype=torch.float32)
    out = torch.arange(size, dtype=torch.float32)
    if flip:
        out = out.flip((0,))
    centers = origin + (out + 0.5) * extent / size - 0.5
    t = ((centers[:, None] - source) / max(extent / size, 1.0)).abs()
    cubic = torch.where(
        t < 1,
        ((1.5 * t - 2.5) * t) * t + 1,
        torch.where(t < 2, ((-0.5 * t + 2.5) * t - 4) * t + 2, 0.0),
    )
    weights = cubic * ((source + 0.5 >= origin) & (source + 0.5 < origin + extent))
    return weights / weights.sum(1, keepdim=True)


def _fractional_resize_cpu(source, ids, boxes, size):
    def as_pixel(x):
        return (x + 0.5).floor().clamp_(0.0, 255.0)

    rendered = []
    for image, (top, left, h, w, flip, *_) in zip(ids.tolist(), boxes.tolist()):
        wx = _fractional_axis(left, w, size, source.shape[-1], bool(flip))
        wy = _fractional_axis(top, h, size, source.shape[-2])
        horizontal = as_pixel(source[image].float() @ wx.T)
        rendered.append(as_pixel(wy @ horizontal).to(torch.uint8))
    return torch.stack(rendered)


def render_locals(source, ids, boxes):
    """The first two locals have fractional crop edges. The last four use integer crops."""
    paired_boxes = boxes[:, :2].reshape(-1, 7)
    paired_ids = ids.repeat_interleave(2)
    if source.is_cuda:
        from ._bicubic import resize

        crops = resize(source, paired_ids, paired_boxes, 48, fractional=True)
    else:
        crops = _fractional_resize_cpu(source, paired_ids, paired_boxes, 48)
    paired = orient_pixels(crops, paired_boxes).unflatten(0, (len(ids), 2))
    other = render_group(source, ids, boxes[:, 2:].int(), 48).unflatten(0, (len(ids), 4))
    return torch.cat((paired, other), 1).flatten(0, 1)
