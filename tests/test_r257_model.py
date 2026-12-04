"""Numerical contracts of the r257 projector and attention blocks."""

import math

import torch

from r257.model.primitives import ScaledLinear, rms_unit


def test_spatial_attention_uses_a_float32_norm_for_bfloat16_heads():
    rng = torch.Generator().manual_seed(252)
    x = torch.randn(16, 52, generator=rng).to(torch.bfloat16).requires_grad_()
    reference = x.detach().clone().requires_grad_()
    scale = reference.float().norm(dim=-1, keepdim=True) / math.sqrt(52) + 1e-4
    expected = reference / scale.to(reference.dtype)
    output = rms_unit(x, fp32_norm=True)

    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    upstream = torch.randn(output.shape, generator=rng, dtype=output.dtype)
    output.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, reference.grad, rtol=0, atol=0)


def test_biasless_scaled_linear_keeps_fan_in_scaling():
    layer = ScaledLinear(4, 3, bias=False)
    x = torch.eye(4)
    torch.testing.assert_close(layer(x), layer.weight.T / 2)
    assert list(dict(layer.named_parameters())) == ["weight"]


def test_global_attention_and_stage_means_ignore_hidden_cells():
    from r257.config import load_recipe
    from r257.model.attention import PositionalPool
    from r257.model.encoder import visible_mean

    recipe = load_recipe()
    pool = PositionalPool(416, recipe["attention_pool"]).eval()
    x = torch.randn(1, 416, 2, 2)
    mask = torch.tensor([[[True, False], [False, False]]])
    changed = x.clone()
    changed[:, :, 0, 0] += torch.randn_like(changed[:, :, 0, 0]) * 100
    torch.testing.assert_close(pool(x, mask), pool(changed, mask), atol=0, rtol=0)
    torch.testing.assert_close(visible_mean(x, ~mask), visible_mean(changed, ~mask), atol=0, rtol=0)
    torch.testing.assert_close(pool(x), pool(x, torch.zeros_like(mask)), atol=0, rtol=0)
