"""Regression tests for interrupted milestones and original-checkpoint resumes."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from r257 import benchmark, checkpoints, probe, train


def test_interrupted_archive_can_be_completed(tmp_path, monkeypatch):
    latest = tmp_path / "latest.pt"
    archive = tmp_path / "checkpoint-002500.pt"
    with monkeypatch.context() as fault:

        def interrupted_link(*args):
            raise OSError("interrupted before archive link")

        fault.setattr(checkpoints, "link_archive", interrupted_link)
        with pytest.raises(OSError, match="interrupted"):
            checkpoints._publish({"step": 2500}, tmp_path, 2500, archive=True)

    assert torch.load(latest, weights_only=True)["step"] == 2500
    assert not archive.exists()
    checkpoints.link_archive(tmp_path, 2500)
    checkpoints.link_archive(tmp_path, 2500)
    assert archive.samefile(latest)


@pytest.mark.parametrize(
    ("option", "module", "function", "log_name"),
    [
        ("eval_data", probe, "score_backbone", "probe.jsonl"),
        ("eval_bundle", benchmark, "score_historical", "benchmark.jsonl"),
    ],
)
def test_resume_completes_only_missing_milestone_rows(
    tmp_path, monkeypatch, option, module, function, log_name
):
    args = SimpleNamespace(out=tmp_path, eval_data=None, eval_bundle=None)
    setattr(args, option, tmp_path / "eval-input")
    if option == "eval_data":
        args.eval_data.write_bytes(b"sample cohort")
    dummy = SimpleNamespace(backbone=None)
    trainer = SimpleNamespace(step=2500, config=train.load_recipe(), ema=dummy, model=dummy)
    log = tmp_path / "dc_gain.jsonl"
    log.write_text('{"step":2500,"gains":{"L4.b4":2.5}}\n{"step":5000,"gains":{"L4.b4":3.0}}\n')
    monkeypatch.setattr(module, function, lambda *args: {"accuracy": 50})
    for _ in range(2):
        recorded = train.rewind_logs(tmp_path, trainer.step)
        train.evaluate_milestone(trainer, args, "cpu", recorded)
    assert len(log.read_text().splitlines()) == 1
    expected = {"step": 2500, "scores": {"accuracy": 50}}
    if option == "eval_data":
        expected["data_sha256"] = train.file_sha256(args.eval_data)
    assert json.loads((tmp_path / log_name).read_text()) == expected
    recorded["dc_gain.jsonl"]["gains"]["L4.b4"] = 26
    with pytest.raises(FloatingPointError, match="exceeded"):
        train.evaluate_milestone(trainer, args, "cpu", recorded)


@pytest.mark.parametrize("plan_hash", sorted(checkpoints.ARCHIVE_PLAN_HASHES))
def test_original_archive_rejects_other_training_pixels(tmp_path, monkeypatch, plan_hash):
    path = tmp_path / "archive.pt"
    state = {
        "format_version": 246,
        "plan_sha256": plan_hash,
        "step": 10,
        "ema_step": 10,
        "sampler_next_step": 10,
    }
    torch.save(state, path)
    monkeypatch.setattr(checkpoints, "load_recipe", lambda: {"train_images": 2, "batch_size": 2})
    pixels_path = tmp_path / "pixels.npy"
    np.save(pixels_path, np.zeros((2, 3, 96, 96), dtype=np.uint8))
    args = SimpleNamespace(data=pixels_path, resume=path, batch_size=None)
    with pytest.raises(ValueError, match="original ordered training images"):
        train.train(args, torch.device("cpu"), 1)


def test_rewind_keeps_log_intact_if_a_completed_line_is_corrupt(tmp_path):
    log = tmp_path / "metrics.jsonl"
    original = '{"step": 1}\ninvalid row\n{"step": 2}\n'
    log.write_text(original)
    with pytest.raises(ValueError, match="line 2"):
        train.rewind_logs(tmp_path, 2)
    assert log.read_text() == original


def test_rewind_recovers_interrupted_last_line(tmp_path):
    log = tmp_path / "metrics.jsonl"
    log.write_text('{"step": 1}\n{"step": 2}\n{"step":')
    assert train.rewind_logs(tmp_path, 1) == {"metrics.jsonl": {"step": 1}}
    assert log.read_text() == '{"step": 1}\n'


@pytest.mark.parametrize(
    ("gain", "masked", "visible", "passes"),
    [(18, 1.5, 1, True), (18.01, 1, 1, False), (10, 1.51, 1, False), (10, 1, 0, False)],
)
def test_screen_gate_checks_dc_and_masked_patch_scale(gain, masked, visible, passes):
    limits = train.load_recipe()["safeguards"]
    gains = {"L4.b4": gain}
    metrics = {"patch_global_vis_rms": visible, "patch_global_mask_rms": masked}
    if passes:
        train.check_gate(gains, metrics, limits)
    else:
        with pytest.raises(FloatingPointError, match="20000 gate"):
            train.check_gate(gains, metrics, limits)
