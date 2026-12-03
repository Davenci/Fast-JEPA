"""Build persistent decoded clips and bounded shared-memory training pools."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import psutil

from rolling_cache import (
    StepSampleCache,
    validate_rolling_geometry,
)
from rolling_cache.distributed_forklift_cache import load_sample_cache
from rolling_cache.forklift_dataset import (
    CachedForkliftDataset,
    CropForkliftSample,
    sample_inputs,
)
from rolling_cache.forklift_source import ForkliftSampleSource, create_sample_source
from rolling_cache.forklift_spawn import ForkliftRollingDataset
from rolling_cache.geometry import field_frame_bytes
from rolling_cache.ipc import configure_linux_abstract_sockets
from rolling_cache.process_info import resolve_rolling_process_info

if TYPE_CHECKING:
    from forklift_data import FastForkliftDataset

workspace_root = Path("/mnt/data/usr/yuanyh").resolve()


@dataclass(frozen=True)
class CacheBuildOptions:
    root: Path
    build_workers: int = 8
    frames_per_shard: int = 512


@dataclass(frozen=True)
class RollingOptions:
    batch_size: int = 64
    window_size: int = 256
    num_loaders: int = 4
    memory_budget_gib: float = 8.0
    seed: int = 0
    namespace: str = "forklift"
    shm_root: Path = Path("/mnt/data/usr/yuanyh/Fast-JEPA/.cache/rolling")
    wait_timeout_s: float = 7200.0


def validate_cache_path(path: Path) -> None:
    if not Path(path).resolve().is_relative_to(workspace_root):
        raise ValueError(f"Cache path must stay inside {workspace_root}: {path}")


def validate_pool_path(path: Path) -> None:
    resolved = Path(path).resolve()
    temporary_root = Path("/dev/shm").resolve()
    if not (
        resolved.is_relative_to(workspace_root)
        or resolved.is_relative_to(temporary_root)
    ):
        raise ValueError(
            f"Rolling pool path must stay inside {workspace_root} or {temporary_root}: {path}"
        )


def build_sample_cache(dataset: FastForkliftDataset, options: CacheBuildOptions) -> StepSampleCache:
    validate_cache_path(options.root)
    if options.build_workers <= 0 or options.frames_per_shard <= 0:
        raise ValueError("Cache build workers and frames per shard must be positive")
    source = ForkliftSampleSource(dataset)
    cache = StepSampleCache(
        source,
        dataset_path=dataset.root,
        source_config={
            "schema": "fast_jepa_forklift_current_image_complete_clip_v2",
            "configuration": asdict(source.config),
            "mapping_digest": source.sample_mapping_digest(),
        },
        root=options.root,
        frames_per_shard=options.frames_per_shard,
        source_factory=partial(create_sample_source, source.config),
        cache_build_workers=options.build_workers,
        write_concurrency=min(options.build_workers, 3),
        open_shard_cache_size=2,
    )
    return cache


def validate_pool_budget(cache: StepSampleCache, options: RollingOptions) -> int:
    if options.memory_budget_gib <= 0 or options.wait_timeout_s <= 0:
        raise ValueError("Rolling memory budget and wait timeout must be positive")
    bytes_per_sample = sum(field_frame_bytes(spec) for spec in cache.field_specs.values())
    required = 2 * options.window_size * options.num_loaders * bytes_per_sample
    budget = options.memory_budget_gib * 1024**3
    available = psutil.virtual_memory().available
    if required > budget or required > available * 0.5:
        raise ValueError(
            f"Rolling pools need {required / 1024**3:.3f} GiB; "
            f"budget={options.memory_budget_gib:.3f} GiB, "
            f"available RAM={available / 1024**3:.3f} GiB"
        )
    print(
        f"Forklift rolling pools: bytes/sample={bytes_per_sample}, "
        f"shared-memory={required / 1024**3:.3f} GiB, "
        f"budget={options.memory_budget_gib:.3f} GiB",
        flush=True,
    )
    return required


def create_training_dataset(
    dataset: FastForkliftDataset,
    cache_options: CacheBuildOptions,
    rolling_options: RollingOptions,
) -> ForkliftRollingDataset:
    configure_linux_abstract_sockets()
    validate_pool_path(rolling_options.shm_root)
    process_info = resolve_rolling_process_info()
    validate_rolling_geometry(
        cache_options.frames_per_shard,
        rolling_options.batch_size,
        process_info["local_world_size"],
        window_size=rolling_options.window_size,
        num_loaders=rolling_options.num_loaders,
    )
    cache = build_sample_cache(dataset, cache_options)
    validate_pool_budget(cache, rolling_options)
    configuration = SimpleNamespace(
        rolling_num_loaders=rolling_options.num_loaders,
        rolling_window_size=rolling_options.window_size,
        wait_timeout_s=rolling_options.wait_timeout_s,
        cache_ready_timeout_s=rolling_options.wait_timeout_s,
    )
    return ForkliftRollingDataset(
        sample_source=cache.source,
        sample_cache=cache,
        processor=CropForkliftSample(random_crop=True),
        step_to_processor_inputs=sample_inputs,
        decoded_cache_cfg=configuration,
        batch_size=rolling_options.batch_size,
        seed=rolling_options.seed,
        shm_root=rolling_options.shm_root,
        namespace=rolling_options.namespace,
    )


def create_evaluation_dataset(
    dataset: FastForkliftDataset,
    cache_options: CacheBuildOptions,
    wait_timeout_s: float = 7200.0,
) -> CachedForkliftDataset:
    configure_linux_abstract_sockets()
    cache = build_sample_cache(dataset, cache_options)
    reader = load_sample_cache(cache, wait_timeout_s)
    reader.validate_complete()
    return CachedForkliftDataset(reader)


def build_forklift_datasets(dataset, evaluation, cache_options, rolling_options):
    training_cache = create_training_dataset(dataset, cache_options, rolling_options)
    try:
        evaluation_cache = create_evaluation_dataset(
            evaluation, cache_options, rolling_options.wait_timeout_s
        )
    except BaseException:
        training_cache.close()
        raise
    return training_cache, evaluation_cache
