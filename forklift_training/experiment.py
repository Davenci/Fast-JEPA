from __future__ import annotations

import os
from pathlib import Path

import torch
from rolling_cache.forklift_runtime import (
    RollingEpochCallback,
    shutdown_forklift_loaders,
)
from sdpa_policy import sdpa_kernel_context
from train import (
    build_model,
    build_trainer,
    build_training_module,
    configure_deterministic_math,
    prepare_run_artifacts,
    validate_training_config,
)

from forklift_training.artifacts import record_run_failure, write_forklift_artifacts
from forklift_training.configuration import RunOptions, create_configuration
from forklift_training.data_setup import create_loaders, create_source_datasets
from forklift_training.progress_guard import RequireTrainingProgress
from forklift_training.runtime import ForkliftDataModule, TrainingStateCallback
from rolling_cache import CacheBuildOptions, RollingOptions, build_forklift_datasets


def create_training_components(options: RunOptions, cfg, run_dir: Path, dataset):
    model = build_model(cfg)
    module = build_training_module(cfg, model)
    trainer = build_trainer(cfg, run_dir, logger=False)
    trainer.callbacks.insert(0, RequireTrainingProgress())
    trainer.callbacks.extend(
        [
            RollingEpochCallback(dataset),
            TrainingStateCallback(run_dir, options.save_every),
        ]
    )
    return trainer, module


def run_experiment(options: RunOptions) -> None:
    # 1. Validate the unchanged model configuration and the single-GPU requirement.
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("This entry requires exactly one visible CUDA GPU")
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("STABLEWM_HOME", str(root / "cache"))
    cfg = create_configuration(options)
    validate_training_config(cfg)
    configure_deterministic_math(options.seed)
    run_dir, _ = prepare_run_artifacts(cfg, training_mode="forklift_episode_split")

    training = evaluation = cached_training = None
    loaders = []
    try:
        # 2. Split complete episodes and persist source-dataset normalization.
        training, evaluation, _ = create_source_datasets(options)
        write_forklift_artifacts(options, cfg, training, evaluation)
        # 3. Build decoded disk shards and feed bounded rolling pools to the GPU.
        cache_options = CacheBuildOptions(
            root=options.cache_root.resolve(),
            build_workers=options.cache_build_workers,
        )
        rolling_options = RollingOptions(
            batch_size=options.batch_size,
            window_size=options.rolling_window_size,
            num_loaders=options.rolling_loaders,
            memory_budget_gib=options.memory_budget_gib,
            seed=options.seed,
            namespace=options.output.name,
            shm_root=options.cache_root.resolve() / "shm",
        )
        cached_training, cached_evaluation = build_forklift_datasets(
            training, evaluation, cache_options, rolling_options
        )
        training_loader, evaluation_loader = create_loaders(
            cached_training,
            cached_evaluation,
            options,
        )
        loaders = [training_loader, evaluation_loader]
        data_module = ForkliftDataModule(training_loader, evaluation_loader)

        # 4. Reuse the original model, loss, optimizer and trainer callbacks.
        trainer, module = create_training_components(
            options, cfg, run_dir, cached_training
        )
        with sdpa_kernel_context(cfg.sdpa_backend):
            trainer.fit(
                model=module,
                datamodule=data_module,
                ckpt_path=str(options.resume) if options.resume is not None else None,
            )
    except BaseException as error:
        record_run_failure(run_dir, error)
        raise
    finally:
        # 5. Stop consumers before releasing shared pools and source readers.
        shutdown_forklift_loaders(loaders)
        if cached_training is not None:
            cached_training.close()
        if training is not None:
            training.close()
        if evaluation is not None:
            evaluation.close()
