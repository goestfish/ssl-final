"""Spatial self-attention with axial RoPE and positional full-width cross-attention pooling."""

import math
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import BoundedParameter, add_residual, normalize_stream
from .primitives import MPConv2d, MPLinear, drop_path, rms_unit


def tracing_geometry():
    return torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def rope_terms(height, width, inv_freq):
    # The tensor identity also keys device and frequencies. A clean/eval pass
    # may populate the cache before a training pass needs these tensors in backward.
    y = torch.arange(height, dtype=torch.float32, device=inv_freq.device)
    x = torch.arange(width, dtype=torch.float32, device=inv_freq.device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    phase = torch.cat((yy.reshape(-1, 1) * inv_freq, xx.reshape(-1, 1) * inv_freq), -1)
    return phase.cos(), phase.sin()


def full_rope(q, k, height, width, inv_freq):
    # Rotate thirteen pairs for each spatial axis, covering all 52 channels.
    fn = rope_terms.__wrapped__ if tracing_geometry() else rope_terms
    cos, sin = fn(height, width, inv_freq)

    def rotate(x):
        a, b = x.float().reshape(*x.shape[:-1], 26, 2).unbind(-1)
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).to(x.dtype)

    return rotate(q), rotate(k)


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.hidden_channels = channels // 2
        self.head_dim = 52
        self.heads = self.hidden_channels // self.head_dim
        self.register_buffer(
            "inv_freq", 10000.0 ** (-torch.arange(0, 26, 2).float() / 26), persistent=False
        )
        self.qkv = MPConv2d(channels, 3 * self.hidden_channels, 1, centered=False)
        self.projection = MPConv2d(self.hidden_channels, channels, 1, centered=True)
        self.key_token = nn.Parameter(torch.randn(self.heads, self.head_dim))
        self.value_token = nn.Parameter(torch.randn(self.heads, self.head_dim))
        self.sharpness = nn.Parameter(torch.ones(self.heads))
        self.gate = BoundedParameter(channels, self.hidden_channels)
        self.drop_probability = 0.0

    def forward(self, x, variance, *, allow_drop_path=True):
        batch, _, height, width = x.shape
        projected = self.qkv(normalize_stream(x, variance))
        with torch.autocast(x.device.type, enabled=False):
            heads = projected.reshape(batch, self.heads, self.head_dim, 3, height * width)
            q, k, v = rms_unit(heads.permute(3, 0, 1, 4, 2), fp32_norm=True).unbind(0)
            q, k = full_rope(q, k, height, width, self.inv_freq)
            key = rms_unit(self.key_token.float(), fp32_norm=True).to(k.dtype)
            value = rms_unit(self.value_token.float(), fp32_norm=True).to(v.dtype)
            k = torch.cat((k, key[None, :, None, :].expand(batch, -1, -1, -1)), dim=2)
            v = torch.cat((v, value[None, :, None, :].expand(batch, -1, -1, -1)), dim=2)
            k = k * self.sharpness.to(k.dtype).view(1, -1, 1, 1)
            mixed = F.scaled_dot_product_attention(
                q.contiguous(), k.contiguous(), v.contiguous(), scale=1.0 / self.head_dim
            )
            mixed = (
                rms_unit(mixed, fp32_norm=True)
                .transpose(1, 2)
                .reshape(batch, height, width, self.hidden_channels)
            )
        branch = self.projection(mixed.permute(0, 3, 1, 2))
        branch = drop_path(branch, self.drop_probability, self.training and allow_drop_path)
        return add_residual(x, branch, variance, self.gate())

    @torch.no_grad()
    def normalize_tokens_(self) -> None:
        for token in (self.key_token, self.value_token):
            token.copy_(rms_unit(token.float(), fp32_norm=True))


def pool_coords(height, width, device):
    ys = torch.linspace(-1, 1, height, device=device, dtype=torch.float32)
    xs = torch.linspace(-1, 1, width, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    yy, xx = y.square(), x.square()
    return torch.stack((y, x, yy, xx, (yy + xx).sqrt()), -1).reshape(-1, 5)


cached_pool_coords = lru_cache(maxsize=16)(torch.inference_mode(False)(pool_coords))


class PositionalPool(nn.Module):
    def __init__(self, channels, config):
        super().__init__()
        self.channels, self.version = channels, config["version"]
        self.banks, self.heads = config["banks"], config["heads"]
        self.head_dim, self.out_dim = channels // self.heads, 688
        if (channels, self.banks, self.heads) != (416, 2, 8):
            raise ValueError("Expected two banks of eight 52-channel value heads")
        for name in ("key", "value"):
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(config[name + "_seed"])
                setattr(self, name + "_projection", MPLinear(channels, channels, bias=False))
        rng = torch.Generator().manual_seed(config["query_seed"])
        original = torch.randn(self.banks, self.heads, self.head_dim, generator=rng)
        initial = torch.zeros(self.banks, self.heads, channels)
        for head in range(self.heads):
            initial[:, head, head * self.head_dim : (head + 1) * self.head_dim] = original[
                :, head
            ] * math.sqrt(self.heads)
        self.query = nn.Parameter(initial)
        self.sharpness = nn.Parameter(
            torch.tensor(config["bank_sharpness"])[:, None].repeat(1, self.heads)
        )
        rng.manual_seed(config["bias_token_seed"])
        self.key_bias = nn.Parameter(torch.randn(self.heads, self.head_dim, generator=rng))
        self.value_bias = nn.Parameter(torch.randn(self.heads, self.head_dim, generator=rng))
        self.position = MPLinear(5, channels, bias=False)
        self.head_gain = nn.Parameter(torch.ones(1, self.banks, self.heads, 1))
        self.out_proj = MPLinear(self.banks * channels, self.out_dim, bias=False)

    @torch.no_grad()
    def normalize_weight_(self):
        for parameter in (self.query, self.key_bias, self.value_bias):
            parameter.copy_(rms_unit(parameter.float()))

    def attention_weights(self, keys, mask=None):
        queries = rms_unit(self.query.float())
        full_keys = rms_unit(keys).flatten(-2)
        physical = torch.einsum("shc,bnc->bshn", queries, full_keys)
        bias = (queries * rms_unit(self.key_bias.float()).flatten()).sum(-1)
        scores = torch.cat(
            (physical, bias[None, ..., None].expand(keys.size(0), -1, -1, -1)), dim=-1
        )
        # Each full-width query starts in a single head slice scaled by sqrt(heads).
        # This divisor gives both spatial and bias keys the same cosine-logit scale.
        divisor = math.sqrt(self.channels * self.head_dim)
        logits = scores * (self.sharpness[..., None] / divisor)
        if mask is not None:
            # The learned bias key remains available even for a fully hidden map.
            hidden = F.pad(mask.flatten(1), (0, 1), value=False)
            logits = logits.masked_fill(hidden[:, None, None, :], -torch.inf)
        return logits.softmax(-1)

    def forward(self, x, mask=None):
        batch, _, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2).float()
        coords = (pool_coords if tracing_geometry() else cached_pool_coords)(
            height, width, x.device
        )
        positional_keys = self.position(coords)
        shape = (batch, height * width, self.heads, self.head_dim)
        keys = (self.key_projection(tokens).float() + positional_keys.float()).reshape(shape)
        values = self.value_projection(tokens).reshape(shape).float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            weights = self.attention_weights(keys, mask)
            mixed = torch.einsum("bshn,bnhd->bshd", weights[..., :-1], rms_unit(values))
            mixed = mixed + weights[..., -1:] * rms_unit(self.value_bias.float())
            headed = (mixed * self.head_gain.float()).flatten(1)
        return self.out_proj(headed).to(x.dtype)
