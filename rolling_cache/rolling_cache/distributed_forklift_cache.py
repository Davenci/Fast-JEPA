"""Coordinate disk-cache construction and shared-pool shutdown across ranks."""

from __future__ import annotations

import time

import torch.distributed as distributed
from torch.utils.data import DataLoader

from rolling_cache.process_info import resolve_rolling_process_info
from rolling_cache.sample_source import StepSampleCache


def load_sample_cache(cache: StepSampleCache, wait_timeout_s: float):
    if wait_timeout_s <= 0:
        raise ValueError("Cache wait timeout must be positive")
    process_info = resolve_rolling_process_info()
    if process_info["rank"] == 0:
        return cache.build()
    deadline = time.monotonic() + wait_timeout_s
    while not cache.is_ready():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Rank 0 did not finish the evaluation cache: {cache.cache_dir}")
        time.sleep(0.2)
    return cache.load()


def shutdown_forklift_loaders(loaders: list[DataLoader]) -> None:
    """Stop persistent DataLoader consumers before closing rolling pools."""
    for loader in loaders:
        iterator = loader._iterator
        if iterator is not None:
            iterator._shutdown_workers()
            loader._iterator = None


def close_forklift_datasets(
    loaders: list[DataLoader], training, *, synchronize: bool = True
) -> None:
    """Stop every rank's consumers before signalling shared rolling pools to close."""
    shutdown_forklift_loaders(loaders)
    if synchronize and distributed.is_available() and distributed.is_initialized():
        distributed.barrier()
    if training is not None:
        training.close()
