"""Materialize learned weight projections and activation coefficients for CPU inference."""

import copy
import math

import torch
from torch import nn

from ..model.blocks import ResidualBlock, add_residual
from ..model.prelu import coefficients
from ..model.primitives import MPConv2d, MPLeakyReLU, MPLinear


class FrozenActivation(nn.Module):
    def __init__(self, activation):
        super().__init__()
        slope, gain, _ = coefficients(activation.effective_logits())
        bias = activation.effective_bias()
        for name, value in {
            "slope": slope,
            "gain": gain,
            "bias": bias,
            "offset": 0.5 * (1 + slope) * bias,
        }.items():
            self.register_buffer(name, value.reshape(1, -1, 1, 1).detach())

    def forward(self, x):
        shifted = x.float() + self.bias
        return (torch.where(shifted < 0, shifted * self.slope, shifted) - self.offset) * self.gain


def conv(weight, stride=1, padding=0, groups=1):
    outputs, inputs, height, width = weight.shape
    layer = nn.Conv2d(
        inputs * groups,
        outputs,
        (height, width),
        stride=stride,
        padding=padding,
        groups=groups,
        bias=False,
    )
    layer.weight.copy_(weight)
    return layer


class FrozenResidual(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.conv1 = block.conv1
        for index, activation in ((2, block.act1), (3, block.act2)):
            src = getattr(block, f"conv{index}")
            weight = src.projected(activation.effective_logits()) / math.sqrt(src.fan_in)
            setattr(self, f"conv{index}", conv(weight, padding=src.padding, groups=src.groups))
            setattr(self, f"act{index - 1}", FrozenActivation(activation))
        self.register_buffer("alpha", block.gate().detach())

    def forward(self, x, variance, *, allow_drop_path=False):
        branch = x.float() * variance.float().rsqrt().reshape(1, -1, 1, 1)
        branch = self.conv2(self.act1(self.conv1(branch)))
        branch = self.conv3(self.act2(branch))
        return add_residual(x, branch, variance, self.alpha)


class StemActivation(nn.Module):
    def __init__(self, activation):
        super().__init__()
        self.slope = activation.alpha
        self.gain = activation.gain

    def forward(self, x):
        return self.gain * torch.where(x < 0, self.slope * x, x)


def _freeze(module):
    for name, original in list(module.named_children()):
        child = original
        if isinstance(child, ResidualBlock):
            child = FrozenResidual(child)
        if isinstance(child, MPConv2d):
            child = conv(child.effective_weight(), stride=child.stride, padding=child.padding)
        elif isinstance(child, MPLinear):
            value = child.effective_weight()
            layer = nn.Linear(child.in_features, child.out_features, bias=child.has_bias)
            if child.has_bias:
                layer.weight.copy_(value[:, :-1])
                layer.bias.copy_(value[:, -1])
            else:
                layer.weight.copy_(value)
            child = layer
        elif isinstance(child, MPLeakyReLU):
            child = StemActivation(child)
        else:
            _freeze(child)
        if child is not original:
            setattr(module, name, child)


@torch.no_grad()
def freeze_for_export(backbone):
    trunk = copy.deepcopy(backbone).cpu().eval()
    _freeze(trunk)
    return trunk.requires_grad_(False)
