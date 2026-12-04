"""Pillow-compatible uint8 photometry and spatial sub-photometric blending."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def pillow_color_tables(device):
    """128 MiB of reusable GPU lookup tables, built once outside timed training."""
    codes = np.arange(1 << 24, dtype=np.uint32)
    pixels = np.empty((len(codes), 3), dtype=np.uint8)
    pixels[:, 0] = codes >> 16
    pixels[:, 1] = codes >> 8
    pixels[:, 2] = codes
    tables = []
    for input_mode, output_mode in [("RGB", "HSV"), ("HSV", "RGB")]:
        converted = (
            np.asarray(
                Image.fromarray(pixels.reshape(4096, 4096, 3), mode=input_mode).convert(output_mode)
            )
            .reshape(-1, 3)
            .astype(np.int32)
        )
        packed = (converted[:, 0] << 16) | (converted[:, 1] << 8) | converted[:, 2]
        tables.append(torch.from_numpy(packed).to(device))
    return tables


def gray_uint8(x):
    # Pillow's RGB->L integer arithmetic (including rounding).
    return ((x[:, 0:1] * 19595 + x[:, 1:2] * 38470 + x[:, 2:3] * 7471 + 32768) / 65536).floor()


class Photometry(nn.Module):
    def __init__(self, device):
        super().__init__()
        rgb_to_hsv, hsv_to_rgb = pillow_color_tables(device)
        self.register_buffer("rgb_to_hsv", rgb_to_hsv)
        self.register_buffer("hsv_to_rgb", hsv_to_rgb)
        self.register_buffer("mean", torch.tensor(MEAN, device=device)[None, :, None, None])
        self.register_buffer("std", torch.tensor(STD, device=device)[None, :, None, None])

    def hue(self, x, factor):
        rgb = x.to(torch.int64)
        code = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
        hsv = self.rgb_to_hsv[code]
        shift = (factor * 255).to(torch.int32)[:, None, None]
        h = ((hsv >> 16) + shift) & 255
        code = ((h << 16) | (hsv & 65535)).long()
        rgb = self.hsv_to_rgb[code]
        return torch.stack([(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255], 1).float()

    def gaussian(self, x, sigma):
        images, channels, height, width = x.shape
        axis = torch.arange(-3, 4, device=x.device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (axis[None, :] / sigma[:, None]).square())
        kernel = kernel / kernel.sum(1, keepdim=True)
        weights = kernel.repeat_interleave(channels, dim=0)[:, None, None, :]
        planes = x.reshape(1, images * channels, height, width)
        result = F.conv2d(
            F.pad(planes, (3, 3, 0, 0), mode="reflect"), weights, groups=images * channels
        )
        result = F.conv2d(
            F.pad(result, (0, 0, 3, 3), mode="reflect"),
            weights.transpose(-1, -2),
            groups=images * channels,
        )
        return result.reshape_as(x).round().clamp(0, 255)


def _affine_jitter(x, op, factor):
    # PIL brightness blends against black, saturation against luminance, and
    # contrast against the rounded spatial mean of that same luminance.
    gray = gray_uint8(x)
    center = (gray.mean((-2, -1), keepdim=True) + 0.5).floor()
    anchor = torch.where(op == 2, gray, torch.where(op == 1, center, 0.0))
    return (anchor + factor * (x - anchor)).clamp_(0.0, 255.0).floor_()


@torch.no_grad()
def fixed_shape_pixels(photo, crops, params):
    order = params[:, :4].long()
    hue_position = (order == 3).long().argmax(1, keepdim=True)
    slots = torch.arange(3, device=crops.device)[None, :]
    before_hue = slots < hue_position
    # Compact the three affine operations in their sampled order. Hue only
    # needs one full-batch call to the two large Pillow lookup tables.
    affine = order.gather(1, slots + (~before_hue).long())
    factors = params[:, 4:7].gather(1, affine.clamp_min(0))
    enabled = order[:, :1] >= 0
    # A factor of one with an integer anchor is an exact uint8 identity.
    prefix = torch.where(enabled & before_hue, factors, 1.0)
    suffix = torch.where(enabled & ~before_hue, factors, 1.0)
    x = crops.float()
    for i in range(3):
        x = _affine_jitter(x, affine[:, i, None, None, None], prefix[:, i, None, None, None])
    x = torch.where(enabled[:, :, None, None], photo.hue(x, params[:, 7]), x)
    for i in range(3):
        x = _affine_jitter(x, affine[:, i, None, None, None], suffix[:, i, None, None, None])
    x = torch.where(params[:, 8, None, None, None] != 0, gray_uint8(x), x)
    blur = params[:, 9] != 0
    sigma = torch.where(blur, params[:, 10], 1.0)
    x = torch.where(blur[:, None, None, None], photo.gaussian(x, sigma), x)
    return torch.where((params[:, 11, None, None, None] != 0) & (x >= 128), 255 - x, x)


def blended_pixels(photo, crops, primary, secondary, enabled, logits, temperature):
    """Softly mix two independently colored versions using a smooth spatial field."""

    def without_blended_solarize(settings):
        settings = settings.clone()
        settings[..., 11] = torch.where(enabled, 0.0, settings[..., 11])
        return settings.reshape(-1, 12)

    base = fixed_shape_pixels(photo, crops, without_blended_solarize(primary))
    indices = enabled.flatten().nonzero(as_tuple=True)[0]
    if indices.numel():
        secondary = without_blended_solarize(secondary).index_select(0, indices)
        second = fixed_shape_pixels(photo, crops.index_select(0, indices), secondary)
        field = F.interpolate(
            logits.flatten(0, 1).index_select(0, indices),
            size=crops.shape[-2:],
            mode="bicubic",
            align_corners=False,
        )
        weights = (field / temperature).softmax(dim=1)
        mixed = weights[:, :1] * base.index_select(0, indices) + weights[:, 1:] * second
        base.index_copy_(0, indices, mixed.clamp_(0.0, 255.0))
    return base
