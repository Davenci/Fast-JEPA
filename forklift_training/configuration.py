from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from omegaconf import OmegaConf


@dataclass(frozen=True)
class RunOptions:
    dataset: Path
    output: Path
    cache_root: Path
    steps: int = 10000
    devices: int = 1
    batch_size: int = 64
    workers: int = 4
    cache_build_workers: int = 8
    rolling_loaders: int = 4
    rolling_window_size: int = 256
    memory_budget_gib: float = 8.0
    save_every: int = 1000
    eval_every: int = 1000
    eval_batches: int = 4
    seed: int = 0
    eval_seed: int = 12345
    horizon: int = 16
    episode_indices: Path | None = None
    resume: Path | None = None


def parse_arguments() -> RunOptions:
    root = Path(__file__).resolve().parents[1]
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    parser = argparse.ArgumentParser(
        description="Train unchanged Fast-JEPA on forklift plans"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/train"),
    )
    parser.add_argument(
        "--output", type=Path, default=root / "outputs" / "forklift" / timestamp
    )
    parser.add_argument("--cache-root", type=Path, default=root / "cache" / "forklift")
    parser.add_argument("--episode-indices", type=Path)
    parser.add_argument("--resume", type=Path)
    numeric_defaults = {
        "steps": 10000,
        "devices": int(os.environ.get("LOCAL_WORLD_SIZE", "1")),
        "batch-size": 64,
        "workers": 4,
        "cache-build-workers": 8,
        "rolling-loaders": 4,
        "rolling-window-size": 256,
        "save-every": 1000,
        "eval-every": 1000,
        "eval-batches": 4,
        "seed": 0,
        "eval-seed": 12345,
        "horizon": 16,
    }
    for name, default in numeric_defaults.items():
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--memory-budget-gib", type=float, default=8.0)
    options = RunOptions(**vars(parser.parse_args()))
    validate_options(options)
    return options


def validate_options(options: RunOptions) -> None:
    workspace = Path("/mnt/data/usr/yuanyh").resolve()
    for path in (options.output, options.cache_root):
        if not path.resolve().is_relative_to(workspace):
            raise ValueError(
                f"Output and cache paths must be inside {workspace}: {path}"
            )
    positive = (
        options.steps,
        options.devices,
        options.batch_size,
        options.cache_build_workers,
        options.rolling_loaders,
        options.rolling_window_size,
        options.memory_budget_gib,
        options.save_every,
        options.eval_every,
        options.eval_batches,
        options.horizon,
    )
    if min(positive) <= 0 or min(options.workers, options.seed, options.eval_seed) < 0:
        raise ValueError(
            "Sizes and intervals must be positive; workers and seeds nonnegative"
        )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != options.devices:
        raise ValueError("Use scripts/train_forklift_distributed.sh for multiple GPUs")
    if world_size > 1 and not any(
        argument == "--output" or argument.startswith("--output=")
        for argument in sys.argv
    ):
        raise ValueError("Distributed training requires one explicit shared --output")
    if options.horizon != 16:
        raise ValueError("Forklift target plans contain exactly 16 points")
    if options.batch_size < 2:
        raise ValueError(
            "Batch size must be at least two for the unchanged batch normalizers"
        )
    if not options.dataset.is_dir():
        raise FileNotFoundError(options.dataset)
    if options.resume is not None and not options.resume.is_file():
        raise FileNotFoundError(options.resume)


def create_configuration(options: RunOptions):
    root = Path(__file__).resolve().parents[1]
    base = OmegaConf.load(root / "training" / "config" / "fast" / "pusht.yaml")
    forklift = OmegaConf.load(root / "configs" / "forklift.yaml")
    overrides = {
        "output_model_name": str(options.output.resolve()),
        "seed": options.seed,
        "data": {"dataset": {"name": str(options.dataset.resolve())}},
        "model": {
            "action_encoder": {"input_dim": options.horizon * 7},
            "intent_actor": {"action_dim": options.horizon * 7},
        },
        "trainer": {
            "max_steps": options.steps,
            "devices": options.devices,
            "strategy": "ddp_find_unused_parameters_false"
            if options.devices > 1
            else "auto",
            "use_distributed_sampler": False,
            "max_epochs": -1,
            "val_check_interval": options.eval_every,
            "check_val_every_n_epoch": None,
            "limit_val_batches": options.eval_batches,
            "log_every_n_steps": min(10, options.steps),
        },
        "loader": {
            "batch_size": options.batch_size,
            "num_workers": options.workers,
            "persistent_workers": options.workers > 0,
        },
    }
    return OmegaConf.merge(base, forklift, overrides)
