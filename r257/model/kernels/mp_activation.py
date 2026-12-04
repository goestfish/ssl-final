"""Fused CUDA forward and first-order backward for the MP activation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(X, Y, N, SLOPE: tl.constexpr, GAIN: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, mask=i < N, other=0).to(tl.float32)
    neg = x.to(tl.int32, bitcast=True) < 0
    y = tl.where(neg, x * SLOPE, x) * GAIN
    tl.store(Y + i, y, mask=i < N)


@triton.jit
def _backward(X, DY, DX, N, SLOPE: tl.constexpr, GAIN: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, mask=i < N, other=0).to(tl.float32)
    neg = x.to(tl.int32, bitcast=True) < 0
    dy = tl.load(DY + i, mask=i < N, other=0).to(tl.float32) * GAIN
    tl.store(DX + i, tl.where(neg, dy * SLOPE, dy), mask=i < N)


class FusedMPActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slope, gain, out_dtype):
        if not x.is_contiguous() and not (
            x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last)
        ):
            x = x.contiguous()
        y = torch.empty_like(x, dtype=out_dtype)
        block = 512
        _forward[(triton.cdiv(x.numel(), block),)](x, y, x.numel(), slope, gain, block)
        ctx.save_for_backward(x)
        ctx.slope, ctx.gain = slope, gain
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        if dy.stride() != x.stride():
            fmt = (
                torch.channels_last
                if x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last)
                else torch.contiguous_format
            )
            dy = dy.contiguous(memory_format=fmt)
        dx = torch.empty_like(x)
        block = 512
        _backward[(triton.cdiv(x.numel(), block),)](
            x, dy, dx, x.numel(), ctx.slope, ctx.gain, block
        )
        return dx, None, None, None
