"""Regression tests for mask routing, sampling, and angular spreading."""

import torch

from r257.objectives.patches import agreement_sums, sampled_visible_rows
from r257.objectives.spreading import image_spread, patch_group_spread


def test_masked_agreement_routes_gradient_to_source_only():
    # Aligned integer cell centers give an exact correspondence in both directions.
    maps = torch.ones(2, 1, 3, 4, 4)
    maps[1].mul_(3)
    maps.requires_grad_()
    locals_ = torch.ones(6, 1, 3, 4, 4, requires_grad=True)
    boxes = torch.zeros(8, 1, 7, dtype=torch.int)
    boxes[:, :, 2:4] = 96
    mask = torch.zeros(2, 1, 4, 4, dtype=torch.bool)
    mask[1, 0, 1, 2] = True
    sums, counts, _ = agreement_sums(maps, locals_, boxes, mask)
    assert counts.tolist() == [30, 1, 186]
    grad, local_grad = torch.autograd.grad(sums[1], (maps, locals_), allow_unused=True)
    assert not grad[0].any()
    assert grad[1, 0, :, 1, 2].gt(0).all()
    assert grad.count_nonzero() == 3
    assert local_grad is None or not local_grad.any()
    assert sums[1].item() == 4


def test_visible_sampling_matches_shards():
    maps = torch.arange(2 * 4 * 16).reshape(2, 4, 1, 4, 4).float()
    locals_ = torch.arange(6 * 4 * 4).reshape(6, 4, 1, 2, 2).float()
    mask = torch.zeros(2, 4, 4, 4, dtype=torch.bool)
    mask[1, :, :2, :] = True
    maps[mask[:, :, None]] = -1
    expected = sampled_visible_rows(maps, locals_, mask, seed=252)
    assert expected.ge(0).all()
    for rank in (0, 1):
        batch = slice(rank * 2, (rank + 1) * 2)
        rows = sampled_visible_rows(maps[:, batch], locals_[:, batch], mask[:, batch], 252, 2, rank)
        torch.testing.assert_close(rows, expected.reshape(4, 14, 1)[batch].reshape(-1, 1))


def test_masked_cells_use_paired_local_even_without_visible_global():
    maps = torch.full((2, 1, 1, 4, 4), 3.0, requires_grad=True)
    locals_ = torch.zeros(6, 1, 1, 4, 4, requires_grad=True)
    boxes = torch.tensor([0.0, 0.0, 96.0, 96.0, 0.0, 0.0, 0.0]).expand(8, 1, 7)
    mask = torch.ones(2, 1, 4, 4, dtype=torch.bool)
    sums, counts, coverage = agreement_sums(maps, locals_, boxes, mask, log_step=True)
    assert counts.tolist() == [0, 32, 0]
    assert sums[1].item() == 32 * 9
    assert coverage["mask_fused_coverage_fraction"] == 1
    assert coverage["mask_other_global_coverage_fraction"] == 0


def test_patch_spread_excludes_all_same_image_keys_and_detaches_the_bank():
    tau = 0.25
    data = torch.randn(4, 3, 6, generator=torch.Generator().manual_seed(45))
    bank = data.clone().requires_grad_()
    queries = data.clone().requires_grad_()
    loss = patch_group_spread(queries, bank, 0, tau)
    normalized = torch.nn.functional.normalize(data - data.mean((0, 1)), dim=-1)
    reference = []
    for i in range(len(data)):
        keys = normalized[torch.arange(len(data)) != i].flatten(0, 1)
        reference.append(tau * ((normalized[i] @ keys.T / tau).exp().mean(-1)).log())
    torch.testing.assert_close(loss, torch.stack(reference).mean())
    loss.backward()
    assert bank.grad is None
    assert queries.grad.norm() > 0


def test_image_spread_uses_fifo_as_keys_and_excludes_the_current_self():
    rows = torch.randn(8, 2, 5, generator=torch.Generator().manual_seed(90))
    ref = rows.clone().requires_grad_()
    queries = rows[:4].clone().requires_grad_()
    loss, *_ = image_spread(queries, ref, 0, 0.25)
    shard, *_ = image_spread(queries[2:], ref, 2, 0.25)
    first, *_ = image_spread(queries[:2], ref, 0, 0.25)
    torch.testing.assert_close(loss, (first + shard) / 2)
    live_only, *_ = image_spread(queries, ref[:4], 0, 0.25)
    assert not torch.isclose(loss, live_only)
    loss.backward()
    assert ref.grad is None and queries.grad.norm() > 0
