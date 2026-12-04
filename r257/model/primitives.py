"""Magnitude-preserving weights, fixed activations, and projection reuse across crops."""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch
from torch import nn
from torch.nn import functional as F

EPSILON = 1e-4
_projection_cache = ContextVar("projection_cache", default=None)


@contextmanager
def reuse_projections(enabled=True):
    """Share the differentiable effective weight across global and local forwards."""
    token = _projection_cache.set({} if enabled else None)
    try:
        yield
    finally:
        _projection_cache.reset(token)


def cache_projection(project):
    @wraps(project)
    def cached(module, *args):
        cache = _projection_cache.get()
        if cache is None:
            return project(module, *args)
        if module not in cache:
            cache[module] = project(module, *args)
        return cache[module]

    return cached


def normalize_rows(weight: torch.Tensor, centered: bool) -> torch.Tensor:
    """Differentiable source formula: centered W / (eps + ||W||/sqrt(K))."""
    with torch.autocast(device_type=weight.device.type, enabled=False):
        value = weight.float()
        row_dims = tuple(range(1, value.ndim))
        if centered:
            value = value - value.mean(dim=row_dims, keepdim=True)
        # Reduce over complete output rows without flattening/copying an NHWC
        # convolution weight into NCHW on every call. Elementwise operations
        # retain its channels-last layout and the mathematical row definition.
        denominator = EPSILON + torch.linalg.vector_norm(
            value, dim=row_dims, keepdim=True
        ) / math.sqrt(math.prod(value.shape[1:]))
        return value / denominator


class MPWeight(nn.Module):
    """A row-normalized FP32 master weight; forward never mutates this parameter."""

    def __init__(self, shape: tuple[int, ...], *, centered: bool):
        super().__init__()
        self.centered = bool(centered)
        self.fan_in = math.prod(shape[1:])
        self.weight = nn.Parameter(torch.randn(shape, dtype=torch.float32))

    @cache_projection
    def effective_weight(self) -> torch.Tensor:
        return normalize_rows(self.weight, self.centered) / math.sqrt(self.fan_in)

    @torch.no_grad()
    def normalize_weight_(self) -> None:
        # Project the master rows, without fan-in scaling, after optimizer.step.
        # Adam's first/second moments deliberately remain untouched, as in source.
        self.weight.copy_(normalize_rows(self.weight, self.centered))


class MPConv2d(MPWeight):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        centered: bool = True,
    ):
        super().__init__((out_channels, in_channels, kernel_size, kernel_size), centered=centered)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size)
        self.stride = (stride, stride)
        self.padding = (padding, padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.effective_weight(), stride=self.stride, padding=self.padding)


class MPLinear(MPWeight):
    """Bias is an extra normalized constant-input column, as in source biased1x1."""

    def __init__(
        self, in_features: int, out_features: int, *, bias: bool = True, centered: bool = True
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bool(bias)
        super().__init__((out_features, in_features + int(bias)), centered=centered)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.effective_weight()
        return F.linear(x, w[:, :-1], w[:, -1]) if self.has_bias else F.linear(x, w)


class MPLeakyReLU(nn.Module):
    """The source variance-corrected LeakyReLU, including its nonzero output mean."""

    def __init__(self, alpha: float = 0.2, *, followed_by_autocast_conv: bool = False):
        super().__init__()
        self.alpha = float(alpha)
        self.followed_by_autocast_conv = followed_by_autocast_conv
        self.gain = 1 / math.sqrt(((1 + alpha**2) - (1 - alpha) ** 2 / math.pi) / 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float32)
            and not torch.onnx.is_in_onnx_export()
        ):
            from .kernels.mp_activation import FusedMPActivation

            compact = (
                self.followed_by_autocast_conv
                and x.dtype == torch.bfloat16
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
            )
            return FusedMPActivation.apply(
                x, self.alpha, self.gain, torch.bfloat16 if compact else torch.float32
            )
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            return self.gain * torch.where(torch.signbit(x), self.alpha * x, x)


class ScaledLinear(nn.Linear):
    """Equalized fan-in linear: learn raw weights and a bias, with fixed fan-in scaling."""

    def reset_parameters(self):
        nn.init.normal_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        scale = 1 / math.sqrt(self.in_features)
        bias = self.bias * scale if self.bias is not None else None
        return F.linear(x, self.weight * scale, bias)


def rms_unit(x: torch.Tensor, *, fp32_norm: bool = False) -> torch.Tensor:
    """Normalize each channel vector. Spatial attention accumulates its norm in FP32."""
    dtype = torch.float32 if fp32_norm else None
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=dtype)
    denominator = norm / math.sqrt(x.shape[-1]) + EPSILON
    return x / (denominator.to(x.dtype) if fp32_norm else denominator)


def drop_path(branch, probability, training):
    """One Bernoulli per example; preserve the residual's second moment."""
    if not training or probability == 0:
        return branch
    keep = 1.0 - probability
    mask = torch.rand((branch.shape[0], 1, 1, 1), device=branch.device) < keep
    return branch.float() * (mask.float() * (1.0 / math.sqrt(keep)))
