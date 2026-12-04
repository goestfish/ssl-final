"""A shared image-level draw places one complementary hole in each global view."""

import torch

from ..geometry import quarter_turn, sample_target, source_centers


def _draw_rectangles(shapes, active, count, side, rng):
    device, batch = active.device, len(active)
    sizes = shapes[torch.randint(len(shapes), (batch, count), device=device, generator=rng)]
    offsets = torch.rand(batch, count, 2, device=device, generator=rng)
    origins = (offsets * (side + 1 - sizes)).long()
    top, left = origins.unbind(-1)
    bottom, right = (origins + sizes).unbind(-1)
    axis = torch.arange(side, device=device)
    rows, cols = axis[:, None], axis[None, :]
    inside = (
        (rows >= top[..., None, None])
        & (rows < bottom[..., None, None])
        & (cols >= left[..., None, None])
        & (cols < right[..., None, None])
    )
    return torch.cat((origins, sizes), -1), inside & active[:, None, None, None]


def hole_rectangles(boxes, config, step):
    """Choose the second hole with the least physical overlap with the first."""
    batch, device = len(boxes), boxes.device
    aug, holes = config["augmentation"], config["intervention"]
    side = holes["grid"]
    rng = torch.Generator(device=device).manual_seed(aug["mask_seed"] + step)
    active = torch.rand(batch, device=device, generator=rng) < aug["mask_probability"]
    shapes = torch.tensor(holes["shapes"], device=device)
    rect0, mask0 = _draw_rectangles(shapes, active, 1, side, rng)
    rect0, mask0 = rect0[:, 0], mask0[:, 0]
    points = source_centers(boxes[:, 1][None], side, side)
    mapped, inside = sample_target(mask0[:, None], boxes[:, 0], points)
    forbidden = inside[0] & (mapped[0, :, 0] > 0)
    candidates, masks = _draw_rectangles(shapes, active, holes["proposals"], side, rng)
    best = (masks & forbidden[:, None]).sum((-2, -1)).argmin(-1)
    ids = torch.arange(batch, device=device)
    return (
        active,
        torch.stack((rect0, candidates[ids, best]), 1),
        torch.stack((mask0, masks[ids, best])),
    )


def paired_local_boxes(boxes, rectangles, active, side):
    """Map each active global hole back to source pixels for its paired local crop."""
    y, x, h, w = rectangles.unbind(-1)
    u = torch.stack((x, x + w), -1) / side
    v = torch.stack((y, y + h), -1) / side
    top, left, height, width, flip, turns, vflip = boxes[:, :2, :, None].unbind(2)
    v = torch.where(vflip.bool(), 1 - v, v)
    u, v = quarter_turn(u, v, (-turns) % 4)
    u = torch.where(flip.bool(), 1 - u, u)
    xx, yy = left + width * u, top + height * v
    x0, x1 = xx.amin(-1), xx.amax(-1)
    y0, y1 = yy.amin(-1), yy.amax(-1)
    result = boxes.float().clone()
    edges = torch.stack((y0, x0, y1 - y0, x1 - x0), -1)
    result[:, 2:4, :4] = torch.where(active[:, None, None], edges, result[:, 2:4, :4])
    return result
