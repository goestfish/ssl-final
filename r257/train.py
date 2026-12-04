"""Train r257 or 3-tap DR-CR on the challenge images with Python or torchrun."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import tempfile
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from stat import S_IMODE

import numpy as np
import torch
import torch.distributed as dist

from .checkpoints import link_archive, primary_process, read_checkpoint
from .config import RECIPES, load_recipe, recipe_name
from .data import batches, load_pixels
from .diagnostics import dc_gains
from .fingerprints import file_sha256
from .trainer import Trainer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe",
        choices=RECIPES,
        help="Training recipe: r257 (SACReg), drcr (3-tap DR-CR, stage3=0.025), or drcr-s3-05",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/train.parquet"),
        help="Training images in parquet or NCHW uint8 .npy format",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory (defaults to runs/<recipe> for new runs; required with --resume)",
    )
    parser.add_argument("--resume", type=Path, help="Trusted latest.pt or archived checkpoint")
    parser.add_argument(
        "--batch-size", type=int, help="Logical batch across all ranks (r257 used 256)"
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Stop at this update on the original 125k schedule",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument(
        "--eval-data",
        type=Path,
        help="Optional labeled parquet to probe every 2,500 updates",
    )
    evaluation.add_argument(
        "--eval-bundle",
        type=Path,
        help="Historical six-family benchmark bundle to score every 2,500 updates",
    )
    args = parser.parse_args(argv)
    if args.out is None:
        if args.resume is not None:
            parser.error("--out is required when using --resume")
        args.out = Path("runs") / (args.recipe or "r257")
    return args


@contextmanager
def output_directory(path, resume):
    """One writer per run. Keep partial runs recoverable without erasing their logs."""
    lock = None
    try:
        with primary_process() as primary:
            if primary:
                path.mkdir(parents=True, exist_ok=True)
                lock_path = path / ".train.lock"
                prior_run = lock_path.exists()
                latest = path / "latest.pt"
                # Reject an unrelated directory before creating a lock that would
                # make the next attempt look like recovery of an interrupted run.
                if (
                    not prior_run
                    and not latest.exists()
                    and any(entry != lock_path for entry in path.iterdir())
                ):
                    raise ValueError("Expected an empty output directory for a new run")
                lock = lock_path.open("a")
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if latest.exists() and (resume is None or not latest.samefile(resume)):
                    raise ValueError(
                        "Use this directory's latest.pt to resume, or choose a fresh output directory"
                    )
                if not latest.exists():
                    for entry in path.iterdir():
                        if entry == lock_path:
                            continue
                        # A killed first save may leave a temp owned by the previous writer.
                        # Each retry uses a new temp, so existing files can be left untouched.
                        if prior_run and entry.name.startswith(".checkpoint-") and entry.is_file():
                            continue
                        raise ValueError("Expected an empty output directory for a new run")
        yield
    finally:
        if lock is not None:
            lock.close()


def log_row(directory, name, row):
    line = json.dumps(row, allow_nan=False)
    with (directory / name).open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def checkpoint_rows(source, step):
    """Yield committed rows through the resume step, ignoring a torn final append."""
    for number, line in enumerate(source, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if line.endswith("\n"):
                raise ValueError(f"Invalid JSON in {source.name} on line {number}") from exc
            return
        if row["step"] <= step:
            yield row, line


def rewind_logs(directory, step):
    """Trim rows beyond the checkpoint and retain any diagnostics already recorded at it."""
    recorded = {}
    for name in ("metrics.jsonl", "dc_gain.jsonl", "probe.jsonl", "benchmark.jsonl"):
        path = directory / name
        if not path.exists():
            continue
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            tmp = Path(staging) / name
            with path.open() as source, tmp.open("w") as out:
                os.fchmod(out.fileno(), S_IMODE(os.fstat(source.fileno()).st_mode))
                for row, line in checkpoint_rows(source, step):
                    out.write(line.rstrip("\n") + "\n")
                    if row["step"] == step:
                        recorded[name] = row
                        if name == "probe.jsonl" and row.get("data_sha256"):
                            recorded.setdefault("probe_cohorts", set()).add(row["data_sha256"])
            tmp.replace(path)
    return recorded


def check_gate(gains, metrics, limits):
    """At 20k, require both a stable final block and healthy masked patch scale."""
    visible = metrics["patch_global_vis_rms"]
    masked = metrics["patch_global_mask_rms"]
    ratio = masked / visible if visible > 0 else math.inf
    dc = gains["L4.b4"]
    if not (math.isfinite(dc) and dc <= limits["gate_dc_max"]):
        raise FloatingPointError(f"L4.b4 DC gain {dc:g} failed the {limits['gate_step']} gate")
    if not (math.isfinite(ratio) and ratio <= limits["gate_mask_to_visible_max"]):
        raise FloatingPointError(
            f"Masked-to-visible patch RMS {ratio:g} failed the {limits['gate_step']} gate"
        )


def evaluate_milestone(trainer, args, device, recorded=None, *, group=None):
    """Finish pending diagnostics at this step and enforce recorded gain limits."""
    step = trainer.step
    if not step or step % trainer.config["eval_every"]:
        return
    with primary_process(group) as primary:
        if not primary:
            return
        recorded = recorded or {}
        if "dc_gain.jsonl" in recorded:
            gains = recorded["dc_gain.jsonl"]["gains"]
        else:
            gains = dc_gains(trainer.model.backbone)
            log_row(args.out, "dc_gain.jsonl", {"step": step, "gains": gains})
        cap = trainer.config["safeguards"]["dc_abort"]
        if not math.isfinite(gains["L4.b4"]) or gains["L4.b4"] > cap:
            raise FloatingPointError(f"L4.b4 DC gain is nonfinite or exceeded {cap:g} at step {step}")
        if args.eval_data:
            from .probe import score_backbone

            digest = file_sha256(args.eval_data)
            if digest not in recorded.get("probe_cohorts", ()):
                scores = score_backbone(trainer.ema.backbone, args.eval_data, device)
                if digest != file_sha256(args.eval_data):
                    raise ValueError(
                        "The evaluation parquet changed while its scores were being computed"
                    )
                log_row(
                    args.out, "probe.jsonl", {"step": step, "data_sha256": digest, "scores": scores}
                )
        elif args.eval_bundle and "benchmark.jsonl" not in recorded:
            from .benchmark import score_historical

            scores = score_historical(trainer.ema.backbone, args.eval_bundle, device)
            log_row(args.out, "benchmark.jsonl", {"step": step, "scores": scores})


def train(args, device, world, *, eval_group=None):
    requested_recipe = getattr(args, "recipe", None)
    if args.resume:
        config, state = read_checkpoint(args.resume)
        saved_recipe = recipe_name(config)
        if requested_recipe is not None and requested_recipe != saved_recipe:
            raise ValueError(
                f"Checkpoint uses recipe {saved_recipe!r}, which conflicts with --recipe {requested_recipe!r}"
            )
    else:
        config, state = load_recipe(requested_recipe or "r257"), None
    if args.batch_size is not None:
        if state and args.batch_size != config["batch_size"]:
            raise ValueError("A resumed run must keep its logical batch size")
        config["batch_size"] = args.batch_size
    pixels = load_pixels(args.data)
    size = config["batch_size"]
    if not (2 <= size <= len(pixels)) or size % world:
        raise ValueError(
            "The logical batch must fit the data, have at least two images, and divide across ranks"
        )
    digest = hashlib.sha256(memoryview(pixels.numpy())).hexdigest()
    if state and (
        len(pixels) != config["train_images"] or digest != config["training_pixels_sha256"]
    ):
        raise ValueError("Resume requires the original ordered training images")
    config.update(train_images=len(pixels), training_pixels_sha256=digest)
    end = args.stop_after if args.stop_after is not None else config["total_steps"]
    if not 1 <= end <= config["total_steps"] or (state and state["step"] > end):
        raise ValueError(
            "The stopping step must be at or after the checkpoint and fit the 125k schedule"
        )

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = config["speed"]["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = not torch.backends.cudnn.benchmark
    trainer = Trainer(config, pixels, device)
    del pixels
    if state:
        trainer.restore(state)
        del state
    # A resume into a fresh directory also needs a durable starting point.
    archive = trainer.step % config["save_every"] == 0
    if not (args.out / "latest.pt").exists():
        trainer.save(args.out, archive)

    recorded = {}
    with primary_process() as primary:
        if primary:
            if args.resume:
                if archive:
                    link_archive(args.out, trainer.step)
                recorded = rewind_logs(args.out, trainer.step)
            (args.out / "recipe.json").write_text(json.dumps(config, indent=2) + "\n")
    if args.resume:
        evaluate_milestone(trainer, args, device, recorded, group=eval_group)
    if trainer.step == end:
        return
    limits = config["safeguards"]
    for ids in batches(config, trainer.step):
        log = trainer.step < 5 or (trainer.step + 1) % 50 == 0
        row = trainer.update(ids, log=log)
        step = trainer.step
        recorded = {}
        if log:
            with primary_process() as primary:
                if primary:
                    log_row(args.out, "metrics.jsonl", row)
                    if step == limits["gate_step"] and limits["gate_enforced"]:
                        # Only publish a resumable checkpoint once it has passed the gate.
                        gains = dc_gains(trainer.model.backbone)
                        check_gate(gains, row, limits)
                        dc_row = {"step": step, "gains": gains}
                        log_row(args.out, "dc_gain.jsonl", dc_row)
                        recorded["dc_gain.jsonl"] = dc_row
        archive = step % config["save_every"] == 0
        if archive or step % 500 == 0 or step == end:
            trainer.save(args.out, archive)
        evaluate_milestone(trainer, args, device, recorded, group=eval_group)
        if step == end:
            break


def main():
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(args.device, local_rank) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    eval_group = None
    try:
        if world > 1 and (args.eval_bundle or args.eval_data):
            # Rank zero can spend hours scoring the full bundle on CPU. Waiting
            # on a separate host collective keeps the training watchdog intact.
            eval_group = dist.new_group(backend="gloo", timeout=timedelta(days=1))
        with output_directory(args.out, args.resume):
            train(args, device, world, eval_group=eval_group)
    finally:
        if eval_group is not None:
            dist.destroy_process_group(eval_group)
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
