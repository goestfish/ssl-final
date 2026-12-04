"""Tied-offset RMS-PReLU and the Gaussian-mean projection of its following filters."""

import math

import torch
from torch import nn


def sigmoid_pair(theta):
    # Preserve both derivatives even when one sigmoid value rounds to 1.
    # A where-based exponent also preserves the derivative at theta == 0;
    # exp(-abs(theta)) would have the wrong autograd derivative there.
    positive = theta >= 0
    e = torch.exp(torch.where(positive, -theta, theta))
    small, large = e / (1 + e), 1 / (1 + e)
    return torch.where(positive, large, small), torch.where(positive, small, large)


def coefficients(theta):
    a, b = sigmoid_pair(theta)
    q = 1 + a.square() - b.square() / math.pi
    g = (2 / q).sqrt()
    mu = g * b / math.sqrt(2 * math.pi)
    return a, g, mu


def shifted_negative(x, b):
    # At zero threshold retain the original signed-zero branch.
    return torch.where(b == 0, torch.signbit(x), torch.signbit(x + b))


def activation(x, theta, gain=True, *, bias=None):
    a, g, _ = coefficients(theta)
    shape = (1, -1) + (1,) * (x.ndim - 2)
    a = a.reshape(shape)
    if bias is not None:
        bias = bias.reshape(shape)
        neg = shifted_negative(x, bias)
        x = x + bias
    else:
        neg = torch.signbit(x)
    y = torch.where(neg, x * a, x)
    if bias is not None:
        y = y - (0.5 * (1 + a)) * bias
    return y * g.reshape(shape) if gain else y


def project_weight(weight, theta, groups=1, spatial_separate=False, eps=1e-4):
    """Project then normalize with the baseline eps + row RMS convention.

    Returns row-RMS-one weights; convolution callers still divide by sqrt(fan-in).
    The G basis projects each spatial position but retains whole-row normalization.
    """
    _, _, mu = coefficients(theta)
    rows, channels = weight.shape[:2]
    spatial = weight[0, 0].numel()
    w = weight.reshape(groups, rows // groups, channels, spatial)
    m = mu.reshape(groups, 1, channels, 1)
    # Scale invariance permits this rescaling, avoiding a small squared denominator.
    # The scale's derivative cancels identically in the projection.
    scale = m.amax(dim=2, keepdim=True).clamp_min(torch.finfo(m.dtype).tiny)
    m = m / scale
    axes = (2,) if spatial_separate else (2, 3)
    denom = m.square().sum(dim=2, keepdim=True) * (1 if spatial_separate else spatial)
    beta = (w * m).sum(dim=axes, keepdim=True) / denom.clamp_min(torch.finfo(m.dtype).tiny)
    p = (w - beta * m).reshape_as(weight)
    norm = torch.linalg.vector_norm(p.flatten(1), dim=1)
    return p / (eps + norm / math.sqrt(weight[0].numel())).reshape((-1,) + (1,) * (weight.ndim - 1))


class RMSPReLU(nn.Module):
    def __init__(self, channels, fan_in, init_leak=0.2):
        super().__init__()
        self.use_fused = True
        self.coordinate_scale = 1 / math.sqrt(fan_in)
        logit = math.log(init_leak) - math.log1p(-init_leak)
        self.Logits = nn.Parameter(
            torch.full((channels,), logit * math.sqrt(fan_in), dtype=torch.float32)
        )
        self.Bias = nn.Parameter(torch.zeros(channels, dtype=torch.float32))

    def effective_logits(self):
        return self.Logits.float() * self.coordinate_scale

    def effective_bias(self):
        return self.Bias.float() * self.coordinate_scale

    def forward(self, x):
        if (
            self.use_fused
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous(memory_format=torch.channels_last)
            and not torch.onnx.is_in_onnx_export()
            and not torch.jit.is_tracing()
        ):
            from .kernels.tied_prelu import TritonRMSPReLUFn

            with torch.autocast(x.device.type, enabled=False):
                slope, gain, _ = coefficients(self.effective_logits())
                return TritonRMSPReLUFn.apply(x, slope, gain, self.effective_bias())
        with torch.autocast(x.device.type, enabled=False):
            return activation(x.float(), self.effective_logits(), bias=self.effective_bias()).to(
                x.dtype
            )
