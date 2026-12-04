"""Spatial BF16 tied-offset activation; coefficient and MP derivatives stay in PyTorch."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _forward(
    X, A, G, BIAS, Y, M: tl.constexpr, C: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    offsets = rows[:, None] * C + cols[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < C)
    x = tl.load(X + offsets, valid, 0).to(tl.float32)
    a = tl.load(A + cols, cols < C, 0)
    g = tl.load(G + cols, cols < C, 0)
    b = tl.load(BIAS + cols, cols < C, 0)
    u = libdevice.add_rn(x, b[None, :])
    sign_source = tl.where(b[None, :] == 0, x, u)
    neg = sign_source.to(tl.int32, bitcast=True) < 0
    half = libdevice.mul_rn(0.5, libdevice.add_rn(1.0, a))
    offset = libdevice.mul_rn(half, b)
    y_shift = libdevice.sub_rn(tl.where(neg, libdevice.mul_rn(a[None, :], u), u), offset[None, :])
    tl.store(Y + offsets, libdevice.mul_rn(g[None, :], y_shift), valid)


@triton.jit
def _backward(
    X,
    DY,
    A,
    G,
    BIAS,
    DX,
    PARTS,
    M: tl.constexpr,
    C: tl.constexpr,
    BM: tl.constexpr,
    BC: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    offsets = rows[:, None] * C + cols[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < C)
    x = tl.load(X + offsets, valid, 0).to(tl.float32)
    dy = tl.load(DY + offsets, valid, 0).to(tl.float32)
    a = tl.load(A + cols, cols < C, 0)
    g = tl.load(G + cols, cols < C, 0)
    b = tl.load(BIAS + cols, cols < C, 0)
    u = libdevice.add_rn(x, b[None, :])
    neg = tl.where(b[None, :] == 0, x, u).to(tl.int32, bitcast=True) < 0
    half = libdevice.mul_rn(0.5, libdevice.add_rn(1.0, a))
    shifted = libdevice.sub_rn(
        tl.where(neg, libdevice.mul_rn(a[None, :], u), u), libdevice.mul_rn(half, b)[None, :]
    )
    upstream = dy * g[None, :]
    dx = tl.where(neg, upstream * a[None, :], upstream)
    tl.store(DX + offsets, dx, valid)
    tile = tl.program_id(0) * C
    stride = tl.cdiv(M, BM) * C
    # Keep the shared offset derivative separate. Eager broadcasting sums
    # this intermediate before the products with b and (1+a).
    tl.store(PARTS + tile + cols, tl.sum(tl.where(neg, upstream * u, 0), 0), cols < C)
    tl.store(PARTS + stride + tile + cols, tl.sum(dy * shifted, 0), cols < C)
    tl.store(PARTS + 2 * stride + tile + cols, tl.sum(dx, 0), cols < C)
    tl.store(PARTS + 3 * stride + tile + cols, tl.sum(upstream, 0), cols < C)


class TritonRMSPReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, g, b):
        c = x.shape[1]
        m = x.numel() // c
        y = torch.empty_like(x, memory_format=torch.channels_last)
        grid = (triton.cdiv(m, 64), triton.cdiv(c, 32))
        _forward[grid](x, a, g, b, y, m, c, 64, 32, enable_fp_fusion=False)
        ctx.save_for_backward(x, a, g, b)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, a, g, b = ctx.saved_tensors
        c = x.shape[1]
        m = x.numel() // c
        grad = grad.contiguous(memory_format=torch.channels_last)
        dx = torch.empty_like(x, memory_format=torch.channels_last)
        tiles = triton.cdiv(m, 128)
        parts = torch.empty((4, tiles, c), device=x.device, dtype=torch.float32)
        _backward[(tiles, triton.cdiv(c, 32))](
            x, grad, a, g, b, dx, parts, m, c, 128, 32, enable_fp_fusion=False
        )
        slope, dg, bias_input, up = parts.sum(dim=1).unbind(0)
        return dx, slope - (up * b) * 0.5, dg, bias_input - up * (0.5 * (1 + a))
