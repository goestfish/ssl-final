"""Read the challenge training images and reproduce its shuffled, drop-last epochs."""

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_pixels(path):
    """Return uint8 [N, 3, 96, 96] in file order. Encoder training uses every row."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        pixels = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        pixels = np.empty((parquet.metadata.num_rows, 3, 96, 96), dtype=np.uint8)
        index = 0
        for batch in parquet.iter_batches(batch_size=128, columns=["image"]):
            for item in batch.column(0).to_pylist():
                if isinstance(item, dict):
                    data = item.get("bytes")
                    source = io.BytesIO(data) if data is not None else path.parent / item["path"]
                else:
                    source = io.BytesIO(item)
                with Image.open(source) as image:
                    if image.size != (96, 96):
                        raise ValueError(f"Expected a 96px square at row {index}, got {image.size}")
                    pixels[index] = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
                index += 1
    else:
        raise ValueError("Expected the challenge .parquet file or an originals.npy cache")
    if pixels.ndim != 4 or pixels.shape[1:] != (3, 96, 96) or pixels.dtype != np.uint8:
        raise ValueError("Expected uint8 pixels with shape [images, 3, 96, 96]")
    return torch.from_numpy(np.ascontiguousarray(pixels))


def batches(config, step=0):
    """Yield logical-batch image indices, resuming at the given completed update."""
    count, size = config["train_images"], config["batch_size"]
    end = config["total_steps"]
    if not (1 <= size <= count and 0 <= step <= end):
        raise ValueError("Invalid batch size, training image count or starting step")
    per_epoch = count // size
    while step < end:
        epoch, offset = divmod(step, per_epoch)
        rng = torch.Generator().manual_seed(config["seed"] + epoch)
        permutation = torch.randperm(count, generator=rng).tolist()
        for ordinal in range(offset, min(per_epoch, offset + end - step)):
            yield permutation[ordinal * size : (ordinal + 1) * size]
            step += 1
