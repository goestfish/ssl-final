import pytest
import torch

from r257 import export as exporter


@pytest.mark.parametrize("alias", ["source", "symlink", "hardlink"])
def test_export_preserves_checkpoint_if_output_aliases_source(tmp_path, alias):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"keep these weights")
    output = tmp_path / "model.onnx"
    if alias == "source":
        output = checkpoint
    elif alias == "symlink":
        output.symlink_to(checkpoint)
    else:
        output.hardlink_to(checkpoint)

    with pytest.raises(ValueError, match="source checkpoint"):
        exporter.export(checkpoint, output)
    assert checkpoint.read_bytes() == b"keep these weights"


def test_failed_export_restores_cpu_state_and_leaves_previous_output(tmp_path, monkeypatch):
    previous_threads = torch.get_num_threads()
    previous_rng = torch.get_rng_state()
    threads = 1 if previous_threads != 1 else 2

    def fail_loading(_):
        assert torch.get_num_threads() == threads
        torch.rand(10)
        raise ValueError("incompatible checkpoint")

    monkeypatch.setattr(exporter, "load_backbone", fail_loading)
    output = tmp_path / "model.onnx"
    output.write_bytes(b"last export")
    with pytest.raises(ValueError, match="incompatible checkpoint"):
        exporter.export(tmp_path / "weights.pt", output, threads=threads)
    assert torch.get_num_threads() == previous_threads
    assert torch.equal(torch.get_rng_state(), previous_rng)
    assert output.read_bytes() == b"last export"
