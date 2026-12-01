"""rolling_cache — 可复用的解码缓存/滚动数据流后端。

一个自包含、与具体数据集/训练框架无关的包，用于在视频数据集「解码后总量
放不进内存」时消除逐 epoch 重复解码、并以硬上限的共享内存滚动消费。

三层抽象（共 4 个模块）：
- L1 后端 ``disk_cache``        磁盘解码缓存（唯一真源）
- L1 后端 ``rolling_cache``     ``/dev/shm`` 双 slot 滚动池 + 跨 rank ack
- L2 抽象 ``sample_source``     ``SampleSource`` 协议 + 通用 ``StepSampleCache``
- L3 接入 ``rolling_dataset``    训练接入的 ``IterableDataset``（依赖协议 + processor）

接入一个具体项目只需实现 :class:`SampleSource`（见 ``examples/lerobot_adapter.py``）。
"""

from rolling_cache.cache_index import (
    CacheEntry,
    dataset_dir_for_root,
    group_by_dataset,
    scan_cache_root,
    select_entries,
)
from rolling_cache.cleanup import CleanupReport, delete_cache_entries
from rolling_cache.disk_cache import (
    DiskDecodedCacheBuilder,
    DiskDecodedCacheReader,
    MergedCacheReader,
)
from rolling_cache.geometry import (
    DecodedCacheCapacityError,
    DecodedCacheConfigurationError,
    DecodedCacheError,
    DecodedCacheSchemaError,
    DecodedCacheValidationError,
    plan_rolling_pools,
    plan_strict_shard_ranges,
    plan_strict_windows,
    suggest_rolling_geometry,
    validate_rolling_geometry,
)
from rolling_cache.rolling_cache import (
    PoolBatch,
    PoolFinished,
    RollingDecodedCacheError,
    RollingDecodedCacheReader,
    RollingMultiNodeError,
    RollingPoolCapacityError,
    RollingStateError,
    resolve_rolling_process_info,
)
from rolling_cache.sample_source import SampleSource, StepSampleCache

_LAZY_EXPORTS = {
    "CacheBuildOptions": "rolling_cache.forklift_adapter",
    "RollingOptions": "rolling_cache.forklift_adapter",
    "build_sample_cache": "rolling_cache.forklift_adapter",
    "create_training_dataset": "rolling_cache.forklift_adapter",
    "create_evaluation_dataset": "rolling_cache.forklift_adapter",
    "build_forklift_datasets": "rolling_cache.forklift_adapter",
    "validate_cache_path": "rolling_cache.forklift_adapter",
    "validate_pool_budget": "rolling_cache.forklift_adapter",
    "RollingEpochCallback": "rolling_cache.forklift_runtime",
    "shutdown_forklift_loaders": "rolling_cache.forklift_runtime",
    "configure_linux_abstract_sockets": "rolling_cache.ipc",
    "CompositeRollingDataset": "rolling_cache.rolling_dataset",
    "CompositeSample": "rolling_cache.rolling_dataset",
    "RollingShardedDataset": "rolling_cache.rolling_dataset",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(module_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS.keys()))


__all__ = [
    # disk_cache
    "DiskDecodedCacheBuilder",
    "DiskDecodedCacheReader",
    "MergedCacheReader",
    "plan_rolling_pools",
    "plan_strict_shard_ranges",
    "plan_strict_windows",
    "suggest_rolling_geometry",
    "validate_rolling_geometry",
    # rolling_cache
    "RollingDecodedCacheReader",
    "PoolBatch",
    "PoolFinished",
    "resolve_rolling_process_info",
    # sample_source
    "SampleSource",
    "StepSampleCache",
    # cache_index / cleanup（缓存目录反查与按数据集删除）
    "CacheEntry",
    "CleanupReport",
    "dataset_dir_for_root",
    "delete_cache_entries",
    "group_by_dataset",
    "scan_cache_root",
    "select_entries",
    # rolling_dataset
    "RollingShardedDataset",
    "CompositeRollingDataset",
    "CompositeSample",
    # forklift adapter/runtime
    "CacheBuildOptions",
    "RollingOptions",
    "build_sample_cache",
    "create_training_dataset",
    "create_evaluation_dataset",
    "build_forklift_datasets",
    "validate_cache_path",
    "validate_pool_budget",
    "RollingEpochCallback",
    "shutdown_forklift_loaders",
    "configure_linux_abstract_sockets",
    # exceptions
    "DecodedCacheError",
    "DecodedCacheSchemaError",
    "DecodedCacheValidationError",
    "DecodedCacheCapacityError",
    "DecodedCacheConfigurationError",
    "RollingDecodedCacheError",
    "RollingMultiNodeError",
    "RollingPoolCapacityError",
    "RollingStateError",
]

__version__ = "0.1.0"
