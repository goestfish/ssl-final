"""Degenerate readouts must not silently score a ridge or cosine probe."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from r257.probe import micro_precision, score_backbone


def test_zero_norm_retrieval_vector_is_rejected():
    features = np.array([[1, 0], [0, 0], [0, 1]], dtype=np.float32)
    with pytest.raises(ValueError, match="nonzero embedding norms"):
        micro_precision(features, np.array([0, 1, 2]))


def test_constant_nonzero_backbone_is_rejected_before_ridge():
    class ConstantEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(()))

        def maps(self, images, *, allow_drop_path):
            return images.new_ones((len(images), 208, 1, 1)), images.new_ones(
                (len(images), 416, 1, 1)
            )

        def pool(self, stage4):
            return self.scale * stage4.new_ones((len(stage4), 688))

    sample = Path(__file__).resolve().parents[1] / "data" / "sample.parquet"
    with pytest.raises(ValueError, match="688D readout is constant"):
        score_backbone(ConstantEncoder(), sample)


def test_recovery_preserves_legacy_scores_and_reuses_only_same_cohort(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from r257 import probe, train
    from r257.fingerprints import file_sha256

    a, b = tmp_path / "A.parquet", tmp_path / "B.parquet"
    a.write_bytes(b"cohort A")
    b.write_bytes(b"cohort B")
    step = 2500
    dummy = SimpleNamespace(backbone=None)
    trainer = SimpleNamespace(step=step, config=train.load_recipe(), model=dummy, ema=dummy)
    args = SimpleNamespace(out=tmp_path, eval_bundle=None)
    path = tmp_path / "probe.jsonl"
    legacy = {"step": step, "scores": {"accuracy": 20}}
    path.write_text(json.dumps(legacy) + "\n")
    monkeypatch.setattr(train, "dc_gains", lambda *args: {"L4.b4": 2.5})
    calls = []

    def score(backbone, path, device):
        calls.append(path)
        return {"accuracy": 50}

    monkeypatch.setattr(probe, "score_backbone", score)
    for cohort in (a, b, a):
        args.eval_data = cohort
        recorded = train.rewind_logs(tmp_path, step)
        train.evaluate_milestone(trainer, args, "cpu", recorded)

    assert calls == [a, b]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0] == legacy
    assert [row["data_sha256"] for row in rows[1:]] == [file_sha256(a), file_sha256(b)]
