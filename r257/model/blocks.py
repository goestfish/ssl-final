"""Gated residual blocks, stage variance propagation, and polyphase downsampling."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .prelu import RMSPReLU, project_weight
from .primitives import MPConv2d, cache_projection, drop_path


class BoundedParameter(nn.Module):
    """Zero-initialized, per-channel residual gate in fan-in-scaled coordinates."""

    def __init__(self, channels, fan_in):
        super().__init__()
        self.Value = nn.Parameter(torch.zeros(channels, dtype=torch.float32))
        self.coordinate_scale = 1 / math.sqrt(fan_in)

    def forward(self):
        with torch.autocast(self.Value.device.type, enabled=False):
            return torch.tanh(self.Value.float() * self.coordinate_scale)


def normalize_stream(x, variance):
    """Scale the residual stream by its accumulated per-channel standard deviation."""
    with torch.autocast(x.device.type, enabled=False):
        return x.float() * variance.float().rsqrt().reshape(1, -1, 1, 1)


def add_residual(skip, branch, variance, alpha):
    with torch.autocast(skip.device.type, enabled=False):
        return skip.float() + branch.float() * alpha.reshape(
            1, -1, 1, 1
        ), variance.float() + alpha.square()


class ProjectedConv(nn.Module):
    """Convolution with each filter projected off the preceding PReLU mean."""

    def __init__(self, cin, cout, kernel, groups):
        super().__init__()
        self.groups = groups
        self.padding = kernel // 2
        self.fan_in = cin // groups * kernel**2
        self.weight = nn.Parameter(torch.randn(cout, cin // groups, kernel, kernel))

    @cache_projection
    def projected(self, theta):
        with torch.autocast(self.weight.device.type, enabled=False):
            return project_weight(self.weight.float(), theta.float(), groups=self.groups, eps=1e-4)

    def forward(self, x, theta):
        w = self.projected(theta) / math.sqrt(self.fan_in)
        return F.conv2d(x, w, padding=self.padding, groups=self.groups)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        h = self.hidden_channels = 2 * channels
        self.groups = h // 104
        if h % 104:
            raise ValueError("Expected 104 input channels per convolution group")
        self.conv1 = MPConv2d(channels, h, 1, centered=True)
        self.act1 = RMSPReLU(h, channels)
        self.conv2 = ProjectedConv(h, h, 3, self.groups)
        self.act2 = RMSPReLU(h, self.conv2.fan_in)
        self.conv3 = ProjectedConv(h, channels, 1, 1)
        self.gate = BoundedParameter(channels, h)
        self.drop_probability = 0.0

    @torch.no_grad()
    def normalize_following_weights_(self):
        for conv, act in ((self.conv2, self.act1), (self.conv3, self.act2)):
            conv.weight.copy_(conv.projected(act.effective_logits()))

    def forward(self, x, variance, *, allow_drop_path=True):
        branch = self.act1(self.conv1(normalize_stream(x, variance)))
        branch = self.act2(self.conv2(branch, self.act1.effective_logits()))
        branch = self.conv3(branch, self.act2.effective_logits())
        branch = drop_path(branch, self.drop_probability, self.training and allow_drop_path)
        return add_residual(x, branch, variance, self.gate())


class Stage(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, *, allow_drop_path: bool = True):
        variance = torch.ones(1, device=x.device, dtype=torch.float32)
        for block in self.blocks:
            x, variance = block(x, variance, allow_drop_path=allow_drop_path)
        return normalize_stream(x, variance)


class PolyphaseDownsampler(nn.Module):
    """Fixed depthwise low pass and two staggered phase summaries per channel."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        taps = torch.tensor([1.0, 2.0, 1.0])
        # Embed each phase's 3x3 lowpass into a 4x4 stencil. The four pair
        # averages are exactly representable dyadic coefficients in FP32.
        phases = torch.zeros(4, 4, 4)
        for phase, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            phases[phase, dy : dy + 3, dx : dx + 3] = torch.outer(taps, taps) / 16
        pairs = torch.tensor([[[0, 2], [1, 3]], [[0, 1], [2, 3]]])
        kernel = phases[pairs].mean(2)[torch.arange(channels) % 2].reshape(2 * channels, 1, 4, 4)
        self.register_buffer(
            "kernel", kernel.contiguous(memory_format=torch.channels_last), persistent=False
        )

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            if not torch.jit.is_tracing() and (x.shape[-2] % 2 or x.shape[-1] % 2):
                raise ValueError("Polyphase downsampling requires even spatial dimensions")
            return F.conv2d(
                x.float(), self.kernel, stride=2, padding=1, groups=self.channels
            ).contiguous(memory_format=torch.channels_last)
