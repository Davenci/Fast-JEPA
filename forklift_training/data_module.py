from __future__ import annotations

from pathlib import Path

import lightning as pl
import torch
from rolling_cache import CacheBuildOptions, RollingOptions, build_forklift_datasets
from rolling_cache.forklift_runtime import (
    RollingEpochCallback,
    close_forklift_datasets,
)
from train import prepare_run_artifacts

from forklift_training.artifacts import write_forklift_artifacts
from forklift_training.configuration import RunOptions
from forklift_training.data_setup import create_loaders, create_source_datasets


class ForkliftDataModule(pl.LightningDataModule):
    """Prepare shared artifacts after Lightning initializes the process group."""

    def __init__(self, options: RunOptions, configuration):
        super().__init__()
        self.options = options
        self.configuration = configuration
        self.sources = []
        self.caches = []
        self.loaders = []
        self.ready = False
        self.artifacts_created = False

    def setup(self, stage: str) -> None:
        if stage != "fit":
            raise ValueError("Forklift training DataModule supports only fit")
        if self.ready:
            return
        options = self.options
        if self.trainer.is_global_zero:
            prepare_run_artifacts(
                self.configuration, training_mode="forklift_episode_split"
            )
            self.artifacts_created = True
            training, evaluation, _ = create_source_datasets(options)
            self.sources = [training, evaluation]
            write_forklift_artifacts(options, self.configuration, training, evaluation)
        self.trainer.strategy.barrier("forklift_run_artifacts")
        if not self.trainer.is_global_zero:
            training, evaluation, _ = create_source_datasets(options)
            self.sources = [training, evaluation]
        cache_options = CacheBuildOptions(
            root=options.cache_root.resolve(), build_workers=options.cache_build_workers
        )
        rolling_options = RollingOptions(
            batch_size=options.batch_size,
            window_size=options.rolling_window_size,
            num_loaders=options.rolling_loaders,
            memory_budget_gib=options.memory_budget_gib,
            seed=options.seed,
            namespace="forklift",
            shm_root=Path("/dev/shm/fast-jepa-runs") / options.output.resolve().name,
        )
        self.caches = list(
            build_forklift_datasets(*self.sources, cache_options, rolling_options)
        )
        self.loaders = list(create_loaders(*self.caches, options))
        self.trainer.callbacks.insert(0, RollingEpochCallback(self.caches[0]))
        self.ready = True

    def train_dataloader(self):
        return self.loaders[0]

    def val_dataloader(self):
        return self.loaders[1]

    def on_after_batch_transfer(self, batch, dataloader_idx):
        pixels = batch["pixels"]
        if pixels.dtype != torch.uint8:
            raise TypeError("Forklift caches must provide uint8 pixels")
        batch["pixels"] = pixels.float().div_(255).mul_(2).sub_(1)
        return batch

    def close(self, synchronize: bool) -> None:
        training = self.caches[0] if self.caches else None
        close_forklift_datasets(self.loaders, training, synchronize=synchronize)
        self.loaders = []
        self.caches = []
        for source in self.sources:
            source.close()
        self.sources = []

    def teardown(self, stage: str) -> None:
        self.close(synchronize=True)
