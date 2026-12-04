"""Score frozen single-view r257 readouts on the original six-suite-v1 image bundle.

Provide the prepared clean96 NumPy bundle with its source-cifar-flowers, dtd,
pets and food directories. The benchmark verifies the original image and split
checksums, fits ridge probes and scores both readouts from one backbone pass.
"""

import argparse
import copy
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from ._benchmark_metrics import score_features
from .fingerprints import file_sha256
from .model import Readout

SOURCES = ("imagenette", "galaxy10", "eurosat")
TRANSFER = ("cifar", "flowers", "dtd", "pets", "food")
MANIFESTS = {
    "source-cifar-flowers/ready.json": "dcb3bd3918c26d775814f3d511945a0d0c707e37f62ab0a1cf3de98bc85a0e11",
    "extras-ready.json": "8a1a2a01b6fb39b9b126a4aa65443be0ccedcec8d70da3f7916d56f1d38f79ff",
}


def verify(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"Historical evaluation file differs from the canonical bundle: {path}")


class EvaluationBundle:
    """Read only the pinned pixels, labels and splits required by the six scores."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.hashes = {}
        for name, digest in MANIFESTS.items():
            path = self.root / name
            verify(path, digest)
            record = json.loads(path.read_bytes())
            for filename, metadata in record["files"].items():
                relative = Path(name).parent / filename
                self.hashes[str(relative)] = metadata["sha256"]

    def path(self, name):
        path = self.root / name
        verify(path, self.hashes[name])
        return path

    def array(self, name):
        return np.load(self.path(name), allow_pickle=False, mmap_mode="r")


@contextmanager
def evaluation_precision(device):
    """Use the archive's FP32 inference settings, then return control to training."""
    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with (
            torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=False,
                deterministic=True,
                allow_tf32=False,
            ),
            torch.autocast(device.type, enabled=False),
            torch.inference_mode(),
        ):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul


def datasets(bundle, embed):
    """Yield one cohort's raw features at a time, sharing the backbone pass over widths."""
    base = "source-cifar-flowers"
    for name in SOURCES:
        prefix = f"{base}/source/{name}"
        features = embed(bundle.array(prefix + "-pixels.npy"))
        labels = bundle.array(prefix + "-labels.npy").copy()
        yield name, features, labels, None, None
        del features

    prefix = f"{base}/cifar"
    yield (
        "cifar",
        embed(bundle.array(prefix + "/train-pixels.npy")),
        bundle.array(prefix + "/train-labels.npy").copy(),
        embed(bundle.array(prefix + "/test-pixels.npy")),
        bundle.array(prefix + "/test-labels.npy").copy(),
    )

    for name in ("flowers", "dtd", "pets", "food"):
        if name == "flowers":
            prefix = f"{base}/flowers"
            # Primary Flowers protocol fits on the 1,020 official training examples.
            fit = bundle.array(prefix + "/train-indices.npy")
            test = bundle.array(prefix + "/test-indices.npy")
        else:
            prefix = name
            manifest = json.loads(bundle.path(prefix + "/manifest.json").read_bytes())
            fit, test = manifest["fit"], manifest["test"]
        features = embed(bundle.array(prefix + "/pixels.npy"))
        labels = bundle.array(prefix + "/labels.npy")
        yield name, features[fit], labels[fit], features[test], labels[test]
        del features


def summarize(cohorts):
    # Three source cohorts collectively make up one sixth of the historical score.
    result = {}
    for metric in ("accuracy_percent", "micro_p10_percent"):
        source_mean = sum(cohorts[name][metric] for name in SOURCES) / len(SOURCES)
        result[metric] = (source_mean + sum(cohorts[name][metric] for name in TRANSFER)) / 6
    return {**result, "datasets": cohorts}


def score_historical(backbone, bundle, device, *, batch_size=128):
    """Return both single-view readouts' six-family scores and all eight component scores."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    bundle = EvaluationBundle(bundle)
    if next(backbone.parameters()).device != device:
        backbone = copy.deepcopy(backbone).to(device)
    reader = Readout(backbone, width=1024).to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    def embed(pixels):
        features = np.empty((len(pixels), 1024), dtype=np.float32)
        for start in range(0, len(pixels), batch_size):
            x = torch.from_numpy(pixels[start : start + batch_size].copy()).to(
                device, dtype=torch.float32
            )
            features[start : start + len(x)] = reader((x / 255 - mean) / std).cpu().numpy()
        return features

    results = {688: {}, 1024: {}}
    with evaluation_precision(device):
        for name, fit, fit_labels, test, test_labels in datasets(bundle, embed):
            for width, scores in results.items():
                query = None if test is None else test[:, :width]
                scores[name] = score_features(
                    fit[:, :width], fit_labels, query, test_labels, device
                )
    return {"readouts": {str(width): summarize(scores) for width, scores in results.items()}}


def main():
    from .checkpoints import load_backbone

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--bundle", required=True, type=Path, help="The prepared six-suite-v1 directory"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    result = score_historical(
        load_backbone(args.checkpoint), args.bundle, args.device, batch_size=args.batch_size
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
