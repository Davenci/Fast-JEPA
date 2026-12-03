from __future__ import annotations

import os
from pathlib import Path

import torch
from sdpa_policy import sdpa_kernel_context
from train import (
    build_model,
    build_trainer,
    build_training_module,
    configure_deterministic_math,
    validate_training_config,
)

from forklift_training.artifacts import record_run_failure
from forklift_training.configuration import RunOptions, create_configuration
from forklift_training.data_module import ForkliftDataModule
from forklift_training.mlflow_logging import create_mlflow_logger
from forklift_training.progress_guard import RequireTrainingProgress
from forklift_training.runtime import TrainingStateCallback


def create_training_components(options: RunOptions, configuration):
    model = build_model(configuration)
    module = build_training_module(configuration, model)
    run_dir = options.output.resolve()
    logger = create_mlflow_logger(options)
    trainer = build_trainer(
        configuration, run_dir, logger=logger if logger is not None else False
    )
    trainer.callbacks.insert(0, RequireTrainingProgress())
    trainer.callbacks.append(TrainingStateCallback(run_dir, options.save_every))
    return trainer, module


def run_experiment(options: RunOptions) -> None:
    # 1. Validate the visible GPUs and preserve the original numerical policy.
    if not torch.cuda.is_available() or torch.cuda.device_count() < options.devices:
        raise RuntimeError(f"Training requires {options.devices} visible CUDA GPUs")
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("STABLEWM_HOME", str(root / "cache"))
    configuration = create_configuration(options)
    validate_training_config(configuration)
    configure_deterministic_math(options.seed, configuration.sdpa_backend)
    # 2. Let Lightning initialize DDP before any shared artifacts or caches are built.
    data_module = ForkliftDataModule(options, configuration)
    trainer, module = create_training_components(options, configuration)
    try:
        # 3. Reuse the original forward, losses, optimizer and model structure.
        with sdpa_kernel_context(configuration.sdpa_backend):
            trainer.fit(
                model=module,
                datamodule=data_module,
                ckpt_path=str(options.resume) if options.resume is not None else None,
            )
    except BaseException as error:
        metadata = options.output / "run_metadata.json"
        if data_module.artifacts_created and metadata.is_file():
            record_run_failure(options.output, error)
        data_module.close(synchronize=False)
        raise
