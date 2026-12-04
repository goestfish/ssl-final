# r257 and DR-CR training and inference

`r257` trains a magnitude-preserving image encoder on the 7,500 challenge images. It predicts features across multi-scale crops—including one masked hole per global view—and combines centered two-scale spherical spreading with covariance regularization on image and patch representations. The training model has **14,753,732 parameters**; inference and export use the **8,609,424-parameter EMA backbone**.

Two covariance regularizers are supported on the same architecture, data pipeline, dense masked patch branch, and schedule:

- **`r257`** (default, pinned in [`recipe.json`](recipe.json)): grouped SACReg (full OAS-shrunk Gaussian KL on `z`, 128D random orthogonal slices on `h` and `stage3`).
- **`drcr`** (`--recipe drcr`, plus `--recipe drcr-s3-05`): **3-tap Dual-Ridge Covariance Regularization (DR-CR)** on full-width `z` (128D), `h` (688D), and `stage3` (208D) features, retaining `z` spherical spread and the entire dense masked patch branch unchanged.

## Quickstart: train and resume

Run from the repository root. Training reads `data/train.parquet` by default and writes checkpoints to `runs/<recipe>` unless `--out` is specified.

```bash
uv sync
uv run python training_data.py

# 4-GPU training (matches the 256 logical batch / 125k schedule)
uv run torchrun --standalone --nproc-per-node=4 -m r257.train                 # r257
uv run torchrun --standalone --nproc-per-node=4 -m r257.train --recipe drcr   # 3-tap DR-CR

# Single-GPU (or CPU) training / short smoke test
uv run python -m r257.train --recipe drcr --stop-after 100
```

The logical batch is 256 images across all ranks. AdamW uses zero weight decay; the learning rate warms up linearly to `0.02` over 2,000 updates and decays by cosine to `0.0002` at 125,000 updates. Use `--stop-after N` to stop early on the full 125k schedule, or `--batch-size` for a smaller logical batch when testing locally.

To resume from `latest.pt` or any archived checkpoint (`r257` or `r261` format-246 archives are both supported), pass `--resume` and `--out`:

```bash
uv run torchrun --standalone --nproc-per-node=4 -m r257.train \
    --resume runs/drcr/latest.pt --out runs/drcr
```

Resume with the same image order, logical batch size, and number of ranks as the checkpoint. Resuming restores the model, optimizer, EMA, mask token, image sampler, per-rank RNG states, FIFO view-mean queue, and (for DR-CR) per-tap within-image scatter buffers. The trainer writes `latest.pt` every 500 updates and immutable `checkpoint-NNNNNN.pt` archives every 2,500 updates, logs metrics to `metrics.jsonl` and residual DC gains to `dc_gain.jsonl`, guards every Cholesky factorization across ranks before `optimizer.step()`, and enforces the 20,000-update stability gate (`L4.b4` DC gain ≤ 18 and masked-to-visible patch RMS ≤ 1.5).

## Recipes

| Recipe | Covariance regularizer | `weights` (`inv` / `z` / `h` / `stage3`) | DR-CR ridges (`eps1` / `eps2`) | OAS cap (`rho_max`) |
| --- | --- | --- | --- | --- |
| `r257` | Grouped SACReg (`z`, sliced `h`, sliced `stage3`) | `0.95` / `1.7139` / `0.05` / `0.03` | `1e-4` (SACReg) | `1.0` |
| `drcr` | 3-tap DR-CR (`z`, `h`, `stage3`) | `0.95` / `1.7139` / `0.05` / `0.025` | `1e-4` / `{z: 0.10, h: 0.10, stage3: 0.02}` | `0.50` |
| `drcr-s3-05` | 3-tap DR-CR (`z`, `h`, `stage3`) | `0.95` / `1.7139` / `0.05` / `0.05` | `1e-4` / `{z: 0.10, h: 0.10, stage3: 0.02}` | `0.50` |

On each DR-CR tap, `objectives/drcr.py` computes the between-image mean covariance `A` and the unbiased pooled within-image view-mean covariance `R` separately for the 2-global and 6-local streams (combining the live batch with one detached FIFO step via `previous` and `prev_scatter_{z,h,stage3}`). Both `A` and `R` share the stream's OAS shrinkage `rho = min(oas(A, n), rho_max)`, and the Gaussian-anchored dual-ridge loss minimizes `(tr(A)/(1+eps1) + ||mu||^2 - logdet(A_reg) + logdet(R_reg)) / (2d) + c(eps1, eps2)`.

## What the model learns

| Component | Behavior |
| --- | --- |
| Crops and holes | Two 96×96 globals and six 48×48 locals per image. With probability 0.75, both globals receive one hole apiece on a 12×12 grid (`5×5`, `5×6`, or `6×5`). For the second global, the sampler picks the least overlapping of 16 candidates in source-image coordinates. The first two locals crop the exact source regions under those holes. Global pooling excludes masked cells. |
| Backbone | Four magnitude-preserving stages with 52, 104, 208, and 416 channels. Stages 3 and 4 interleave grouped residual blocks (tied-offset RMS-PReLU) and 2D rotary spatial attention. The final attention pool outputs 688 features. |
| Image objective | The `688 → 2,048 → 2,048 → 128` projector aligns the two globals and trains locals to predict their detached mean. Covariance regularization (SACReg in `r257`, or full-width 3-tap DR-CR in `drcr`) acts on `z` (128D), `h` (688D), and `stage3` (208D). |
| Dense agreement | A `416 → 512 → 128` patch projector aligns corresponding locations across crops (weights `0.40` visible global, `0.20` masked global, `0.40` local). Masked global cells predict the detached average of available teachers from the other visible global and the paired local cutout. |
| Two-scale spreading | Centered spherical spreading (`tau = 0.25`, weight `0.15`) acts on global/local `z` view means and on the sampled dense patch rows (inside the `0.35`-weighted dense objective), excluding same-image keys. |
| EMA | After each optimizer step, live and then EMA backbone weights receive MP normalization. EMA decay follows a cosine from `0.996` to `0.9995`. Evaluation and export always use EMA weights. |

## Module layout

- [`config.py`](config.py), [`recipe.json`](recipe.json) — recipe presets (`r257`, `drcr`, `drcr-s3-05`) and LR / EMA schedules
- [`data/`](data/) — deterministic epoch sampler, D4/photometric augmentations, paired hole masking, and crop rendering
- [`model/`](model/) — magnitude-preserving backbone, tied-offset RMS-PReLU, rotary spatial attention, attention pool, and projectors
- [`objectives/`](objectives/) — image invariance, SACReg (`sacreg.py`), 3-tap DR-CR (`drcr.py`), dense masked patch agreement (`patches.py`), and two-scale spreading (`spreading.py`)
- [`trainer.py`](trainer.py), [`train.py`](train.py), [`checkpoints.py`](checkpoints.py) — DDP training loop, pre-optimizer finite/Cholesky guards, atomic checkpointing, and resume recovery
- [`deployment/`](deployment/), [`export.py`](export.py) — weight folding, 12-view readout, 19-bit weight packing (< 20 MiB), and ONNX Runtime parity verification

## Evaluate and export

The 1,024D embedding concatenates 688 attention-pooled features, 208 Stage 3 means, and 128 bins of Stage 3 spatial standard deviations. The default ONNX averages 12 views (full image and horizontal flip at 25% each, plus five 72×72 crops and their flips at 5% each), applying `log1p` to standard deviations and L2-normalizing each block before averaging. Input is ImageNet-normalized FP32 `[N, 3, 96, 96]`; output is `[N, 1024]`.

```bash
# Export 12-view competition ONNX (default output: model.onnx) and verify challenge rules
uv run python -m r257.export --checkpoint runs/drcr/latest.pt --output runs/drcr/model.onnx
uv run python test_submission.py runs/drcr/model.onnx
```

Pass `--single-view` to export the raw single-image 1,024D readout instead. The exporter enforces the 20 MiB challenge limit and checks ONNX Runtime parity against PyTorch on CPU before atomically writing the file.

To run the leave-one-out ridge and cosine retrieval probe on a labeled parquet (or pass `--eval-data` during training):

```bash
uv run python -m r257.probe --checkpoint runs/drcr/latest.pt --data data/train.parquet
```

To score against the historical six-family benchmark bundle (`six-suite-v1`, or pass `--eval-bundle` during training):

```bash
uv run python -m r257.benchmark --checkpoint runs/drcr/latest.pt --bundle /path/to/six-suite-v1
```
