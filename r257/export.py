"""Export the r257 EMA encoder in the challenge's NCHW float32 ONNX format."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .checkpoints import load_backbone
from .deployment.folding import freeze_for_export
from .deployment.graph import batch_limited, compact
from .deployment.packing import pack_weights
from .deployment.views import CoverageReadout
from .model import Readout


def export(checkpoint, output, *, single_view=False, threads=2):
    """Write the validated artifact atomically, after checking numerical parity."""
    checkpoint, output = Path(checkpoint), Path(output)
    if checkpoint.exists() and output.exists() and output.samefile(checkpoint):
        raise ValueError("The ONNX output must be separate from the source checkpoint")
    if threads < 1:
        raise ValueError("threads must be positive")

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        # Loading and folding build temporary CPU modules with random initial weights.
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            return _export(checkpoint, output, single_view=single_view, threads=threads)
    finally:
        torch.set_num_threads(previous_threads)


def _export(checkpoint, output, *, single_view, threads):
    backbone = load_backbone(checkpoint)

    def policy(model):
        return Readout(model, 1024).eval() if single_view else CoverageReadout(model).eval()

    native = policy(backbone)
    frozen = policy(freeze_for_export(backbone))
    rng = torch.Generator().manual_seed(42)
    example = torch.randn(1, 3, 96, 96, generator=rng)
    expected = native(example)
    torch.testing.assert_close(frozen(example), expected, atol=2e-4, rtol=1e-4)
    output.parent.mkdir(parents=True, exist_ok=True)
    # The default policy expands each source into 12 images.
    chunk_size = 8 if single_view else 2
    with tempfile.TemporaryDirectory(dir=output.parent) as tmpdir:
        raw_path = Path(tmpdir) / "raw.onnx"
        final_path = Path(tmpdir) / "packed.onnx"
        torch.onnx.export(
            frozen,
            (example,),
            str(raw_path),
            opset_version=17,
            dynamo=False,
            external_data=False,
            input_names=["image"],
            output_names=["embedding"],
            dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
        )
        model = onnx.load(raw_path)
        layers = pack_weights(model.graph)
        compact(batch_limited(model, chunk_size))
        onnx.checker.check_model(model)
        onnx.save(model, final_path)
        size = final_path.stat().st_size
        if size > 20 * 1024**2:
            raise ValueError(f"Submission exceeds the challenge size limit: {size:,} bytes")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(final_path), options, providers=["CPUExecutionProvider"])
        max_error = 0.0
        # Verify an uneven final chunk as well as a single-image batch.
        for count in (1, chunk_size + 1):
            images = example if count == 1 else torch.randn(count, 3, 96, 96, generator=rng)
            target = expected.numpy() if count == 1 else native(images).numpy()
            actual = session.run(["embedding"], {"image": images.numpy()})[0]
            if not np.isfinite(target).all() or not np.isfinite(actual).all():
                raise FloatingPointError("Nonfinite embedding in ONNX export validation")
            np.testing.assert_allclose(actual, target, atol=2e-4, rtol=2e-4)
            max_error = max(max_error, float(np.abs(actual - target).max()))
        final_path.replace(output)
    return size, layers, max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("model.onnx"))
    parser.add_argument(
        "--single-view",
        action="store_true",
        help="Use the raw single-image 1,024D evaluation readout",
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    size, layers, error = export(
        args.checkpoint, args.output, single_view=args.single_view, threads=args.threads
    )
    print(
        f"Saved {args.output} ({size:,} bytes, {layers} packed tensors, maximum parity error {error:.5g})"
    )


if __name__ == "__main__":
    main()
