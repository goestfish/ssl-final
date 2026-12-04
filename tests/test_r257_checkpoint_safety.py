"""Failed training starts and milestone saves preserve existing files."""

import pytest
import torch

from r257.checkpoints import _publish
from r257.train import output_directory


def test_rejected_directory_keeps_existing_checkpoint_like_files(tmp_path):
    config = tmp_path / ".checkpoint-settings"
    config.write_text("belongs to another experiment")
    for _ in range(2):
        with (
            pytest.raises(ValueError, match="empty output directory"),
            output_directory(tmp_path, None),
        ):
            pytest.fail("A nonempty directory was accepted")
    assert not (tmp_path / ".train.lock").exists()
    assert config.read_text() == "belongs to another experiment"


def test_first_save_can_retry_without_removing_unpublished_temp(tmp_path):
    (tmp_path / ".train.lock").touch()
    partial = tmp_path / ".checkpoint-abcdefgh"
    partial.write_bytes(b"partial")
    with output_directory(tmp_path, None):
        _publish({"step": 0}, tmp_path, 0, archive=True)
    assert partial.read_bytes() == b"partial"
    assert (tmp_path / "checkpoint-000000.pt").samefile(tmp_path / "latest.pt")


def test_archive_conflict_preserves_last_committed_checkpoint(tmp_path):
    _publish({"step": 500}, tmp_path, 500, archive=False)
    archive = tmp_path / "checkpoint-002500.pt"
    torch.save({"step": 2500, "existing": True}, archive)
    with pytest.raises(ValueError, match="archive already exists"):
        _publish({"step": 2500, "existing": False}, tmp_path, 2500, archive=True)
    assert torch.load(tmp_path / "latest.pt", weights_only=True) == {"step": 500}
    assert torch.load(archive, weights_only=True) == {"step": 2500, "existing": True}
