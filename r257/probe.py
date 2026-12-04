"""Score single-view EMA embeddings on a user-supplied labeled parquet.

Both widths share one backbone pass. The ridge classifier is the challenge
starter's exact leave-one-out probe. Retrieval uses cosine similarity of the
raw readout with each query excluded from its own gallery.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .model import Readout


def micro_precision(features, labels, k=10):
    """Fraction of retrieved neighbors sharing the query label, with stable ties."""
    k = min(k, len(labels) - 1)
    if k < 1:
        raise ValueError("Retrieval requires at least two labeled rows and a positive k")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Cosine retrieval requires finite, nonzero embedding norms")
    vectors = features / norms
    matches = 0
    for start in range(0, len(labels), 256):
        end = min(start + 256, len(labels))
        scores = vectors[start:end] @ vectors.T
        scores[np.arange(end - start), np.arange(start, end)] = -np.inf
        neighbors = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        matches += np.count_nonzero(labels[neighbors] == labels[start:end, None])
    return k, 100.0 * matches / (len(labels) * k)


@torch.inference_mode()
def score_backbone(backbone, path, device="cpu", *, batch_size=64):
    """Evaluate a labeled file without changing the supplied model or its mode."""
    from datasets import Dataset

    from evaluate import MEAN, STD, UNLABELLED, Ridge

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    path = Path(path)
    ds = Dataset.from_parquet(str(path))
    labels = np.asarray(ds["label"])
    indices = np.flatnonzero(labels != UNLABELLED)
    if len(indices) < 2:
        raise ValueError(f"Only {len(indices)} labeled rows; the probe requires at least two")
    ds = ds.select(indices)
    labels = labels[indices]
    device = torch.device(device)
    if next(backbone.parameters()).device != device:
        backbone = copy.deepcopy(backbone).to(device)
    reader = Readout(backbone, width=1024).to(device)
    batches = []
    for start in range(0, len(labels), batch_size):
        images = [
            np.asarray(im.convert("RGB"), dtype=np.float32)
            for im in ds[start : start + batch_size]["image"]
        ]
        if any(im.shape != (96, 96, 3) for im in images):
            raise ValueError("Expected a parquet of 96×96 RGB images")
        pixels = np.stack(images) / 255.0
        normalized = ((pixels - MEAN) / STD).astype(np.float32).transpose(0, 3, 1, 2)
        features = reader(torch.from_numpy(normalized).to(device))
        if not torch.isfinite(features).all():
            raise FloatingPointError("Non-finite backbone readout")
        batches.append(features.cpu().numpy())

    full = np.concatenate(batches)
    result = {"images": len(labels), "classes": len(np.unique(labels)), "readouts": {}}
    for width in (688, 1024):
        features = full[:, :width]
        if not np.any(features != features[0]):
            raise ValueError(f"The {width}D readout is constant across all labeled images")
        probe = Ridge().fit(features, labels)
        k, precision = micro_precision(features, labels)
        result["readouts"][str(width)] = {
            "ridge_loo_accuracy_percent": 100.0 * float(np.mean(probe.loo_pred == labels)),
            "lambda": float(probe.lam),
            "retrieval_k": k,
            "micro_precision_at_k_percent": precision,
        }
    return result


def main():
    from .checkpoints import load_backbone

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Parquet with 96×96 images and labels (-1 is skipped)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", default=64, type=int)
    args = parser.parse_args()
    scores = score_backbone(
        load_backbone(args.checkpoint), args.data, args.device, batch_size=args.batch_size
    )
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
