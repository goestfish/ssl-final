"""Fused crop, antialiased bicubic resize and horizontal flip for GPU uint8 images."""

import torch
import triton
import triton.language as tl


@triton.jit
def _cubic(x):
    t = tl.abs(x)
    return tl.where(
        t < 1,
        ((1.5 * t - 2.5) * t) * t + 1,
        tl.where(t < 2, ((-0.5 * t + 2.5) * t - 4) * t + 2, 0.0),
    )


@triton.jit
def _resize(
    source,
    ids,
    boxes,
    output,
    N: tl.constexpr,
    SIZE: tl.constexpr,
    FRACTIONAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < N * 3 * SIZE * SIZE
    n = i // (3 * SIZE * SIZE)
    c, y, x = i // (SIZE * SIZE) % 3, i // SIZE % SIZE, i % SIZE
    row = tl.load(ids + n, active, 0)
    top = tl.load(boxes + 5 * n, active, 0)
    left = tl.load(boxes + 5 * n + 1, active, 0)
    height = tl.load(boxes + 5 * n + 2, active, 1)
    width = tl.load(boxes + 5 * n + 3, active, 1)
    flip = tl.load(boxes + 5 * n + 4, active, 0)
    x = tl.where(flip != 0, SIZE - 1 - x, x)
    xx, yy = (x + 0.5) * width / SIZE - 0.5, (y + 0.5) * height / SIZE - 0.5
    if FRACTIONAL:
        # Paired crops start and end on continuous source-image coordinates.
        x_base, y_base = tl.floor(left).to(tl.int32), tl.floor(top).to(tl.int32)
        fx, fy = left - x_base, top - y_base
        xx, yy = xx + fx, yy + fy
        left, top = x_base, y_base
        lo_x, hi_x, lo_y, hi_y = fx - 0.5, fx + width - 0.5, fy - 0.5, fy + height - 0.5
    else:
        lo_x, hi_x, lo_y, hi_y = 0, width, 0, height
    bx, by = tl.floor(xx).to(tl.int32), tl.floor(yy).to(tl.int32)
    if SIZE == 96:
        # Global crops only upsample. The original filter has four cubic taps.
        taps: tl.constexpr = 4
        shift: tl.constexpr = 1
        sx, sy = 1.0, 1.0
    else:
        # Locals can downsample by up to 2x. Widen the antialias filter.
        taps: tl.constexpr = 8
        shift: tl.constexpr = 3
        sx, sy = tl.maximum(width / SIZE, 1.0), tl.maximum(height / SIZE, 1.0)
    nx = tl.full((BLOCK,), 0, tl.float32)
    ny = tl.full((BLOCK,), 0, tl.float32)
    for k in tl.static_range(taps):
        ix, iy = bx + k - shift, by + k - shift
        nx += tl.where((ix >= lo_x) & (ix < hi_x), _cubic((xx - ix) / sx), 0.0)
        ny += tl.where((iy >= lo_y) & (iy < hi_y), _cubic((yy - iy) / sy), 0.0)
    result = tl.full((BLOCK,), 0, tl.float32)
    for ky in tl.static_range(taps):
        iy = by + ky - shift
        valid_y = (iy >= lo_y) & (iy < hi_y)
        wy = tl.where(valid_y, _cubic((yy - iy) / sy), 0.0) / ny
        horizontal = tl.full((BLOCK,), 0, tl.float32)
        for kx in tl.static_range(taps):
            ix = bx + kx - shift
            valid_x = (ix >= lo_x) & (ix < hi_x)
            wx = tl.where(valid_x, _cubic((xx - ix) / sx), 0.0) / nx
            offset = ((row * 3 + c) * 96 + top + iy) * 96 + left + ix
            horizontal += wx * tl.load(source + offset, active & valid_x & valid_y, 0).to(
                tl.float32
            )
        # PIL rounds a horizontal pass to uint8 before the vertical pass.
        result += wy * tl.minimum(255.0, tl.maximum(0.0, tl.floor(horizontal + 0.5)))
    tl.store(
        output + i, tl.minimum(255.0, tl.maximum(0.0, tl.floor(result + 0.5))).to(tl.uint8), active
    )


def resize(source, ids, boxes, size, *, fractional=False):
    output = torch.empty((len(ids), 3, size, size), dtype=torch.uint8, device=source.device)
    _resize[(triton.cdiv(output.numel(), 256),)](
        source, ids.contiguous(), boxes[:, :5].contiguous(), output, len(ids), size, fractional, 256
    )
    return output
