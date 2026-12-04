"""Crop-edge coordinates: x points right, y down. Cell centers are (i + 0.5) / size."""

import torch
from torch.nn import functional as F


def quarter_turn(x, y, turns, last=1.0):
    """Map input coordinates to their output after torch.rot90(..., k, (-2, -1))."""
    odd = (turns % 2) != 0
    u = torch.where(odd, y, x)
    v = torch.where(odd, x, y)
    return torch.where(turns >= 2, last - u, u), torch.where(
        (turns == 1) | (turns == 2), last - v, v
    )


def orient_pixels(crops, boxes):
    """The native resize kernel already applied hflip. Rotate, then vertically flip."""
    batch, channels, height, width = crops.shape
    if height != width:
        raise ValueError("D4 views require square rendered crops")
    y, x = torch.meshgrid(
        torch.arange(height, device=crops.device),
        torch.arange(width, device=crops.device),
        indexing="ij",
    )
    k = boxes[:, 5, None, None].long()
    y = torch.where(boxes[:, 6, None, None].bool(), height - 1 - y, y)
    sx, sy = quarter_turn(x, y, (-k) % 4, width - 1)
    indices = (sy * width + sx).reshape(batch, 1, -1).expand(-1, channels, -1)
    return crops.flatten(2).gather(2, indices).reshape_as(crops)


def cell_centers(height, width, device):
    y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return xx, yy


def box_fields(boxes):
    top, left, h, w, flip, turns, vflip = boxes[..., None, None, :].unbind(-1)
    return top, left, h, w, flip.bool(), turns, vflip.bool()


def source_centers(boxes, height, width):
    """Map post-augmentation feature centers to pixel-edge coordinates in the original."""
    top, left, h, w, flip, turns, vflip = box_fields(boxes)
    u, v = cell_centers(height, width, boxes.device)
    v = torch.where(vflip, 1 - v, v)
    u, v = quarter_turn(u, v, (-turns) % 4)
    u = torch.where(flip, 1 - u, u)
    return left + w * u, top + h * v


def sample_target(target, target_boxes, points):
    """Bilinearly read [B,C,H,W] at original-image points for [V,B] source views."""
    top, left, h, w, flip, turns, vflip = box_fields(target_boxes)
    x, y = points
    u, v = (x - left) / w, (y - top) / h
    u = torch.where(flip, 1 - u, u)
    u, v = quarter_turn(u, v, turns)
    v = torch.where(vflip, 1 - v, v)
    ht, wt = target.shape[-2:]
    # Only count features inside the target's cell-center support. Border padding
    # absorbs sub-ulp errors at an exact endpoint; extrapolated pairs never enter the loss.
    tol = 4 * torch.finfo(u.dtype).eps
    valid = (
        (u >= 0.5 / wt - tol)
        & (u <= 1 - 0.5 / wt + tol)
        & (v >= 0.5 / ht - tol)
        & (v <= 1 - 0.5 / ht + tol)
    )
    views, batch, hs, ws = valid.shape
    grid = torch.stack((2 * u - 1, 2 * v - 1), -1).transpose(0, 1).reshape(batch, views * hs, ws, 2)
    values = F.grid_sample(
        target.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    return values.reshape(batch, -1, views, hs, ws).permute(2, 0, 1, 3, 4), valid


def sample_visible(target, mask, boxes, points):
    # The FP32 grid sampler uses identical taps for the features and the mask.
    packed = torch.cat((target, mask[:, None].to(target.dtype)), dim=1)
    aligned, inside = sample_target(packed, boxes, points)
    return aligned[:, :, :-1], inside & (aligned[:, :, -1] == 0)
