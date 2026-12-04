"""Save portable training state and read archived r257 / r261 checkpoints."""

import os
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .config import load_recipe

# Plan fingerprints for the original r257 run and its two continuations.
ARCHIVE_PLAN_HASHES = {
    "46c066e0c7c73ed9b33a86b7f6e2445a8c4fea7d311ab958c6a09f85dae4754c",
    "96c548439f08bb817452fffbe245f66f03dad3728ea2b6c0d40ef7124910c21e",
    "2864ef1c0ea351ee1b5ccbac0bdc871a0ca7fb9c71089b9e039a4f272bafadbf",
}
# Plan fingerprints for the 3-tap DR-CR r261 archives (4_ws3_025 and 1_3tap_wh05).
DRCR_ARCHIVE_PLAN_HASHES = {
    "a4f88615cd06bb690b5950736b7293c936eee98838b2520bf1cb70cc769de9e4": "drcr",
    "bb649652584300863ed042a7819b685648106d414ff9b493caf6e5c9eebbfe2e": "drcr-s3-05",
}
ARCHIVE_PIXELS_SHA256 = "649409acc5293e8bd52e8c864b003aa1eacf6363846c17616dd16dcd72e748d7"
FORMAT = "r257-v1"


def read_checkpoint(path):
    # Optimizer snapshots include Python and NumPy RNG states. Load trusted files only.
    state = torch.load(path, mmap=True, weights_only=False, map_location="cpu")
    plan_hash = state.get("plan_sha256")
    if state.get("format_version") == FORMAT:
        config = state["config"]
    elif state.get("format_version") == 246 and plan_hash in ARCHIVE_PLAN_HASHES:
        config = load_recipe()
        config["training_pixels_sha256"] = ARCHIVE_PIXELS_SHA256
    elif state.get("format_version") == 246 and plan_hash in DRCR_ARCHIVE_PLAN_HASHES:
        config = load_recipe(DRCR_ARCHIVE_PLAN_HASHES[plan_hash])
        config["training_pixels_sha256"] = ARCHIVE_PIXELS_SHA256
    else:
        raise ValueError(
            "Expected a portable r257/drcr checkpoint or a supported r257/r261 archive"
        )
    if not state["step"] == state["ema_step"] == state["sampler_next_step"]:
        raise ValueError("Checkpoint step, EMA and sampler disagree")
    return config, state


def load_backbone(path):
    """Return the frozen EMA backbone used for evaluation and ONNX submission."""
    from .model import Backbone

    state = torch.load(path, mmap=True, weights_only=False, map_location="cpu")
    if state.get("format_version") == FORMAT:
        config = state["config"]
    elif state.get("format_version") == 246:
        # All format-246 archives (r257, r261, and continuations) share the backbone architecture.
        config = load_recipe()
    else:
        raise ValueError(
            "Expected a portable r257/drcr checkpoint or a supported r257/r261 archive"
        )
    if not state["step"] == state["ema_step"] == state["sampler_next_step"]:
        raise ValueError("Checkpoint step, EMA and sampler disagree")
    backbone = Backbone(config)
    backbone.load_state_dict(state["ema_backbone"], strict=True)
    return backbone.eval().requires_grad_(False)


def rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


@contextmanager
def primary_process(group=None):
    """Run rank-zero I/O and communicate failures before workers continue."""
    distributed = dist.is_initialized()
    primary = not distributed or dist.get_rank() == 0
    error = [None]
    try:
        yield primary
    except Exception as exc:
        error[0] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if distributed:
            dist.broadcast_object_list(error, src=0, group=group)
            if not primary and error[0] is not None:
                raise RuntimeError(f"Rank 0 failed: {error[0]}")


def link_archive(directory, step):
    """Complete an immutable milestone link, including after an interrupted save."""
    latest = directory / "latest.pt"
    archive = directory / f"checkpoint-{step:06d}.pt"
    try:
        os.link(latest, archive)
    except FileExistsError:
        if not latest.samefile(archive):
            raise ValueError(f"Existing archive conflicts with {latest}: {archive}") from None


def _publish(state, directory, step, archive):
    directory = Path(directory)
    if archive:
        target = directory / f"checkpoint-{step:06d}.pt"
        # The output-directory lock serializes publishers. A conflict must leave
        # the last committed checkpoint accessible for recovery.
        if os.path.lexists(target):
            raise ValueError(f"Cannot publish step {step}: archive already exists at {target}")
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".checkpoint-", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as stream:
            torch.save(state, stream)
        # Commit the rolling checkpoint first. Its optional archive can be
        # recreated from the identical inode on restart.
        os.replace(tmp, directory / "latest.pt")
        if archive:
            link_archive(directory, step)
    finally:
        tmp.unlink(missing_ok=True)


def save(directory, step, config, model, ema, objective, optimizer, device, *, archive):
    distributed = dist.is_initialized()
    ranks = dist.get_world_size() if distributed else 1
    states = [None] * ranks
    if distributed:
        dist.all_gather_object(states, rng_state(device))
    else:
        states[0] = rng_state(device)
    with primary_process() as primary:
        if not primary:
            return
        state = {
            "format_version": FORMAT,
            "config": config,
            "step": step,
            "ema_step": step,
            "sampler_next_step": step,
            "encoder": model.backbone.state_dict(),
            "projector": model.projector.state_dict(),
            "patch_projector": model.patch_projector.state_dict(),
            "mask_token": model.mask_token.detach(),
            "ema_backbone": ema.backbone.state_dict(),
            "optimizers": {"main": optimizer.state_dict()},
            "queues": objective.state_dict(),
            "rng_by_rank": states,
        }
        _publish(state, directory, step, archive)


def restore(state, model, ema, objective, optimizer, device):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if len(state["rng_by_rank"]) != world:
        raise ValueError("Resume with the same number of processes as the saved run")
    for module, key in (
        (model.backbone, "encoder"),
        (model.projector, "projector"),
        (model.patch_projector, "patch_projector"),
        (ema.backbone, "ema_backbone"),
    ):
        module.load_state_dict(state[key], strict=True)
    with torch.no_grad():
        model.mask_token.copy_(state["mask_token"])
    objective.restore(state["queues"], state["step"])
    optimizer.load_state_dict(state["optimizers"]["main"])
    rng = state["rng_by_rank"][rank]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda":
        if rng["cuda"] is None:
            raise ValueError("Checkpoint has no CUDA RNG state for this rank")
        torch.cuda.set_rng_state(rng["cuda"], device)
    return state["step"]
