"""Training recipes (r257 and 3-tap DR-CR variants) and zero-based LR / one-based EMA schedules."""

import json
import math
from pathlib import Path

RECIPES = ("r257", "drcr", "drcr-s3-05")

_DRCR_DEFAULTS = {
    "dual_taps": ("z", "h", "stage3"),
    "rho_max": 0.5,
    "epsilon1": 1e-4,
    "epsilon2": {"z": 0.1, "h": 0.1, "stage3": 0.02},
    "stage3_dtype": "float32",
}


def load_recipe(name: str = "r257") -> dict:
    """Return a fresh copy of the requested training recipe."""
    if name not in RECIPES:
        choices = ", ".join(RECIPES)
        raise ValueError(f"Unknown recipe {name!r}; expected one of: {choices}")
    config = json.loads(Path(__file__).with_name("recipe.json").read_text())
    if name == "r257":
        return config
    config["recipe"] = name
    config["drcr"] = {
        "dual_taps": list(_DRCR_DEFAULTS["dual_taps"]),
        "rho_max": _DRCR_DEFAULTS["rho_max"],
        "epsilon1": _DRCR_DEFAULTS["epsilon1"],
        "epsilon2": dict(_DRCR_DEFAULTS["epsilon2"]),
        "stage3_dtype": _DRCR_DEFAULTS["stage3_dtype"],
    }
    config["sacreg"]["weights"]["stage3"] = 0.025 if name == "drcr" else 0.05
    return config


def recipe_name(config) -> str:
    """Return the canonical recipe name for a training config."""
    if "recipe" in config:
        return config["recipe"]
    if not config.get("drcr"):
        return "r257"
    return "drcr-s3-05" if config["sacreg"]["weights"]["stage3"] == 0.05 else "drcr"


def learning_rate(config, step):
    """Learning rate for the next update after step completed updates."""
    warmup = config["warmup_steps"]
    if step < warmup:
        return config["lr"] * (step + 1) / warmup
    fraction = (step - warmup) / (config["total_steps"] - warmup - 1)
    return config["min_lr"] + 0.5 * (config["lr"] - config["min_lr"]) * (
        1 + math.cos(math.pi * fraction)
    )


def ema_decay(config, completed):
    fraction = (completed - 1) / (config["total_steps"] - 1)
    initial, final = config["ema"]["start"], config["ema"]["end"]
    return initial + 0.5 * (final - initial) * (1 - math.cos(math.pi * fraction))
