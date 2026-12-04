"""Unit and integration tests for 3-tap DR-CR, Cholesky guards, and recipe CLI."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from r257 import checkpoints, train
from r257.config import RECIPES, load_recipe, recipe_name
from r257.objectives import Objective
from r257.objectives.drcr import dual_moments, dual_ridge_loss, within_scatter
from r257.trainer import Trainer


def _synthetic_features(batch=8, seed=17):
    rng = torch.Generator().manual_seed(seed)
    return {
        "z": torch.randn(8, batch, 128, generator=rng, requires_grad=True),
        "h": torch.randn(8, batch, 688, generator=rng, requires_grad=True),
        "stage3": torch.randn(8, batch, 208, generator=rng, requires_grad=True),
        "stage4": torch.randn(8, batch, 416, generator=rng, requires_grad=True),
        "patch_global": torch.randn(2, batch, 128, 12, 12, generator=rng, requires_grad=True),
        "patch_local": torch.randn(6, batch, 128, 6, 6, generator=rng, requires_grad=True),
    }


def _synthetic_boxes_and_mask(batch=8):
    boxes = torch.zeros(8, batch, 7)
    boxes[:, :, 2:4] = 96.0
    mask = torch.zeros(2, batch, 12, 12, dtype=torch.bool)
    mask[0, :, 2:7, 2:7] = True
    mask[1, :, 6:11, 5:10] = True
    return boxes, mask


def test_dual_ridge_vanishes_at_isotropic_zero_noise_optimum():
    d = 16
    mean = torch.zeros(2, d, requires_grad=True)
    between = torch.eye(d).expand(2, d, d).clone().requires_grad_()
    noise = torch.zeros(2, d, d, requires_grad=True)
    loss, info, rho, _ = dual_ridge_loss((mean, between, noise, 64), epsilon2=0.1, epsilon1=1e-4)
    assert info.eq(0).all()
    torch.testing.assert_close(loss, torch.zeros(2), atol=1e-6, rtol=0)
    loss.sum().backward()
    torch.testing.assert_close(mean.grad, torch.zeros_like(mean), atol=1e-6, rtol=0)
    # At A = I with shared OAS, dL/dA = 0 and dL/dR > 0 on the diagonal.
    torch.testing.assert_close(between.grad, torch.zeros_like(between), atol=1e-5, rtol=0)
    assert noise.grad.diagonal(dim1=-2, dim2=-1).gt(0).all()
    assert (rho <= 0.5).all()


def test_within_scatter_and_dual_moments_match_pooled_view_variance():
    rng = torch.Generator().manual_seed(261)
    views = torch.randn(8, 6, 5, generator=rng)
    live = torch.stack((views[:2].mean(0), views[2:].mean(0)), dim=1)
    scatter = within_scatter(views)
    mean, between, noise, n = dual_moments((live, scatter))
    assert n == 6
    torch.testing.assert_close(mean, live.mean(0))
    for idx, (group, k) in enumerate(((views[:2], 2), (views[2:], 6))):
        # Variance of the k-view mean is the unbiased within-view covariance divided by k.
        diffs = group - group.mean(0, keepdim=True)
        expected_noise = torch.einsum("kbd,kbe->de", diffs, diffs) / (n * k * (k - 1))
        torch.testing.assert_close(noise[idx], expected_noise)
    # Prior scatter and prior means are strictly detached in two-step FIFO moments.
    prior_means = live.clone().requires_grad_()
    prior_scatter = scatter.clone().requires_grad_()
    live_req = live.clone().requires_grad_()
    scatter_req = scatter.clone().requires_grad_()
    _, between2, noise2, n2 = dual_moments((live_req, scatter_req), (prior_means, prior_scatter))
    assert n2 == 12
    (between2.sum() + noise2.sum()).backward()
    assert prior_means.grad is None and prior_scatter.grad is None
    assert live_req.grad.norm() > 0 and scatter_req.grad.norm() > 0


def test_recipes_and_cli_defaults():
    for name in RECIPES:
        cfg = load_recipe(name)
        assert recipe_name(cfg) == name
    assert "drcr" not in load_recipe("r257")
    assert load_recipe("drcr")["sacreg"]["weights"]["stage3"] == 0.025
    assert load_recipe("drcr-s3-05")["sacreg"]["weights"]["stage3"] == 0.05
    with pytest.raises(ValueError, match="Unknown recipe"):
        load_recipe("unknown")

    assert train.parse_args([]).out == train.Path("runs/r257")
    assert train.parse_args(["--recipe", "drcr"]).out == train.Path("runs/drcr")
    with pytest.raises(SystemExit):
        train.parse_args(["--resume", "runs/drcr/latest.pt"])


def test_drcr_fifo_state_roundtrip_matches_uninterrupted_step():
    cfg = load_recipe("drcr")
    cfg["batch_size"] = 8
    boxes, mask = _synthetic_boxes_and_mask(8)

    obj_live = Objective(cfg)
    f0 = _synthetic_features(8, seed=101)
    loss0, terms0, carry0 = obj_live(f0, boxes, mask, 0, distributed=False, log_step=True)
    assert torch.isfinite(loss0)
    assert terms0["cholesky_failures"].item() == 0
    assert {"z_drcr", "h_drcr", "stage3_drcr"}.issubset(terms0)
    obj_live.commit(carry0, 1)

    saved = {k: v.clone() for k, v in obj_live.state_dict().items()}
    assert set(saved) == {
        "previous",
        "completed",
        "prev_scatter_z",
        "prev_scatter_h",
        "prev_scatter_stage3",
    }

    obj_restored = Objective(cfg)
    obj_restored.restore(saved, 1)

    f1_a = _synthetic_features(8, seed=202)
    f1_b = {k: v.detach().clone().requires_grad_(True) for k, v in f1_a.items()}
    loss_a, _, _ = obj_live(f1_a, boxes, mask, 1, distributed=False, log_step=True)
    loss_b, _, _ = obj_restored(f1_b, boxes, mask, 1, distributed=False, log_step=True)
    torch.testing.assert_close(loss_a, loss_b, atol=0, rtol=0)
    loss_a.backward()
    loss_b.backward()
    for key in ("z", "h", "stage3", "patch_global", "patch_local"):
        torch.testing.assert_close(f1_a[key].grad, f1_b[key].grad, atol=0, rtol=0)


class _TinyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def normalize_weights_(self):
        pass


class _TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _TinyBackbone()
        self.projector = _TinyBackbone()
        self.patch_projector = _TinyBackbone()
        self.mask_token = torch.nn.Parameter(torch.zeros(52))

    def forward(self, glob, loc, mask):
        batch = glob.shape[1]
        rng = torch.Generator().manual_seed(41)
        scale = self.backbone.weight * self.projector.weight * self.patch_projector.weight
        return {
            "z": scale * torch.randn(8, batch, 128, generator=rng),
            "h": scale * torch.randn(8, batch, 688, generator=rng),
            "stage3": scale * torch.randn(8, batch, 208, generator=rng),
            "stage4": scale * torch.randn(8, batch, 416, generator=rng),
            "patch_global": scale * torch.randn(2, batch, 128, 12, 12, generator=rng),
            "patch_local": scale * torch.randn(6, batch, 128, 6, 6, generator=rng),
        }

    def normalize_weights_(self):
        pass


def _lightweight_trainer(cfg, pixels, monkeypatch):
    monkeypatch.setattr("r257.trainer.Encoder", lambda _cfg: _TinyEncoder())
    return Trainer(cfg, pixels, torch.device("cpu"))


def test_cholesky_failure_poisons_loss_and_blocks_optimizer_step(monkeypatch):
    cfg = load_recipe("drcr")
    cfg["batch_size"] = 2
    rng = torch.Generator().manual_seed(9)
    pixels = torch.randint(0, 256, (4, 3, 96, 96), dtype=torch.uint8, generator=rng)
    trainer = _lightweight_trainer(cfg, pixels, monkeypatch)
    before = [p.detach().clone() for p in trainer.model.parameters()]

    real_cholesky_ex = torch.linalg.cholesky_ex

    def failing_cholesky(matrix, *args, **kwargs):
        chol, info = real_cholesky_ex(matrix, *args, **kwargs)
        return chol, torch.ones_like(info)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", failing_cholesky)
    with pytest.raises(FloatingPointError, match="Nonfinite loss or gradient"):
        trainer.update(torch.arange(2), log=True)
    assert trainer.step == 0
    for old, param in zip(before, trainer.model.parameters()):
        torch.testing.assert_close(param, old, atol=0, rtol=0)


@pytest.mark.parametrize("recipe", ("r257", "drcr"))
def test_trainer_two_updates_and_checkpoint_roundtrip_on_cpu(tmp_path, monkeypatch, recipe):
    cfg = load_recipe(recipe)
    cfg["batch_size"] = 2
    rng = torch.Generator().manual_seed(1234)
    pixels = torch.randint(0, 256, (4, 3, 96, 96), dtype=torch.uint8, generator=rng)
    trainer = _lightweight_trainer(cfg, pixels, monkeypatch)
    for step in range(2):
        row = trainer.update(torch.arange(2) + step * 2, log=True)
        assert np.isfinite(row["loss"]) and np.isfinite(row["gradient_norm"])
        assert row["cholesky_failures"] == 0.0
    trainer.save(tmp_path, archive=False)
    loaded_cfg, state = checkpoints.read_checkpoint(tmp_path / "latest.pt")
    assert recipe_name(loaded_cfg) == recipe
    resumed = _lightweight_trainer(loaded_cfg, pixels, monkeypatch)
    resumed.restore(state)
    assert resumed.step == 2


@pytest.mark.parametrize(
    ("plan_hash", "expected_recipe"),
    sorted(checkpoints.DRCR_ARCHIVE_PLAN_HASHES.items()),
)
def test_r261_archive_resolves_recipe_and_rejects_conflicting_flag(
    tmp_path, plan_hash, expected_recipe
):
    path = tmp_path / "r261.pt"
    torch.save(
        {
            "format_version": 246,
            "plan_sha256": plan_hash,
            "step": 30000,
            "ema_step": 30000,
            "sampler_next_step": 30000,
        },
        path,
    )
    cfg, _ = checkpoints.read_checkpoint(path)
    assert recipe_name(cfg) == expected_recipe
    pixels_path = tmp_path / "pixels.npy"
    np.save(pixels_path, np.zeros((2, 3, 96, 96), dtype=np.uint8))
    args = SimpleNamespace(data=pixels_path, resume=path, batch_size=None, recipe="r257")
    with pytest.raises(ValueError, match="conflicts with --recipe"):
        train.train(args, torch.device("cpu"), 1)
