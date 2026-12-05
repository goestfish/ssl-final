# stable-challenge-image

Self-supervised image pretraining submission built around **r257**, a magnitude-preserving single-hole JEPA encoder (14.75M training parameters; 8.61M EMA inference backbone), with optional **3-tap DR-CR** (Dual-Ridge Covariance Regularization).

See the [r257 guide](r257/README.md) for architecture details, hyperparameters, resuming, probing, and benchmarking.

## Quickstart

Run from the repository root:

```bash
# 1. Install dependencies and download the 7,500 challenge training images
uv sync
uv run python training_data.py

# 2. Train on 4 GPUs (logical batch 256, 125k updates)
uv run torchrun --standalone --nproc-per-node=4 -m r257.train                 # r257 baseline
uv run torchrun --standalone --nproc-per-node=4 -m r257.train --recipe drcr   # 3-tap DR-CR

# Or train / smoke-test on a single GPU (or CPU)
uv run python -m r257.train --recipe drcr --stop-after 100

# 3. Export the 12-view 1,024D EMA encoder to ONNX (< 20 MiB) and validate
# The example uses DR-CR. Use runs/r257/latest.pt for r257 or runs/drcr-s3-05/latest.pt for drcr-s3-05.
uv run python -m r257.export --checkpoint runs/drcr/latest.pt --output model.onnx
uv run python test_submission.py model.onnx
```

## Optional CPU smoke test

```bash
smoke_dir=$(mktemp -d)
OMP_NUM_THREADS=2 uv run python -m r257.train --recipe drcr --device cpu \
  --data data/sample.parquet --batch-size 2 --stop-after 1 --out "$smoke_dir/run"
uv run python -m r257.export --checkpoint "$smoke_dir/run/latest.pt" --output "$smoke_dir/model.onnx"
uv run python test_submission.py "$smoke_dir/model.onnx"
```

## Recipes

| Recipe | Flag | Image regularizer | `z` / `h` / `stage3` weights | Output default |
| --- | --- | --- | --- | --- |
| `r257` | *(default)* | Grouped SACReg (full `z`, sliced `h` & `stage3`) | `1.7139` / `0.05` / `0.03` | `runs/r257` |
| `drcr` | `--recipe drcr` | 3-tap DR-CR (`z`, `h`, `stage3`) + `z` spherical spread | `1.7139` / `0.05` / `0.025` | `runs/drcr` |
| `drcr-s3-05` | `--recipe drcr-s3-05` | 3-tap DR-CR (`z`, `h`, `stage3`) + `z` spherical spread | `1.7139` / `0.05` / `0.05` | `runs/drcr-s3-05` |

All three recipes share the same backbone, dense masked patch objective, two-scale spherical spreading (`tau = 0.25`, weight `0.15`), optimizer schedule, and 12-view 1,024D ONNX export.

## Repository layout

- [`r257/`](r257/) — training, model, objectives (SACReg + DR-CR), evaluation, and 19-bit ONNX export (`r257/README.md`)
- [`tests/`](tests/) — unit, numerical contract, recovery, DR-CR, and submission compliance tests (`uv run pytest`)
- [`training_data.py`](training_data.py) — downloads `data/train.parquet`
- [`test_submission.py`](test_submission.py) — validates the exported `model.onnx` against the challenge contract
- [`CHALLENGE.md`](CHALLENGE.md) — competition rules and evaluation protocol

The challenge website is published from `docs/`. Scores come from the administrator’s evaluator. Model files remain private. Participant emails appear only when anonymity is disabled.
