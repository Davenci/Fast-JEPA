"""磁盘解码视频缓存（自包含、可复用）—— 兼容入口。

对于大型 LeRobot 风格视频数据集（每个 epoch 重复解码视频是主要 CPU/IO 开销），
本模块实现一个「解码帧缓存」。

设计参考了 AGN 项目的解码缓存层，但被改写为*自包含*：它只依赖 ``numpy``（memmap）+
``psutil``/``tqdm``（容量报告 / 进度条），且从不 import GR00T 的数据集加载器。
开销最大的部分 —— 把一个帧区间解码成原始 numpy 数组 —— 由调用方通过一个
``decode_fn`` 回调注入，因此同一份缓存可以支撑任意视频后端（torchcodec / decord /
ffmpeg）和任意数据集包装。

实现分层（为控制单文件体量，按内聚职责拆成多个模块，本文件仅 re-export 以保持旧
``from rolling_cache.disk_cache import ...`` 路径不变）：
- ``reader``   读侧：``DiskDecodedCacheReader`` / ``MergedCacheReader``
- ``builder``  写侧：``DiskDecodedCacheBuilder`` / ``ShardWriteGate`` / worker
- ``capacity`` 容量估算与报告

关键特性
--------
- **解码一次、跨 run 复用**：分片写盘并用一个原子 ``READY`` 标记保护；
  ``build`` 路径幂等且可续建（``build_state.json``）。
- **定长分片**：``plan_strict_shard_ranges`` 把数据集切成 ``frames_per_shard``
  大小的分片（尾片可能较短）。分片允许跨越 episode 边界 —— 它们纯粹是物理的、
  按帧索引的布局。
- **strict 窗口**：``plan_strict_windows`` 进一步把每个分片切成
  ``window_size`` 大小的窗口；窗口绝不跨越分片，这是滚动池层并发拷贝窗口的前提。
- **Schema 校验**：``manifest.json`` 记录字段 shape/dtype；不匹配时抛出
  ``DecodedCacheSchemaError``，而不是静默返回错误数据。

消费本磁盘层的滚动 ``/dev/shm`` 池位于 ``rolling_cache.py``。
"""

from __future__ import annotations

from rolling_cache.builder import (
    DiskDecodedCacheBuilder,
    ShardWriteGate,
    disk_cache_worker,
)
from rolling_cache.capacity import (
    cache_capacity_report,
    ensure_cache_capacity,
    log_build_config_and_suggestion,
    log_cache_capacity,
)
from rolling_cache.geometry import (
    DecodedCacheError,
    DecodedCacheSchemaError,
    DecodedCacheValidationError,
    plan_strict_shard_ranges,
)
from rolling_cache.reader import (
    DiskDecodedCacheReader,
    MergedCacheReader,
    field_specs_match,
)

__all__ = [
    "DiskDecodedCacheBuilder",
    "DiskDecodedCacheReader",
    "MergedCacheReader",
    "ShardWriteGate",
    "disk_cache_worker",
    "field_specs_match",
    "cache_capacity_report",
    "ensure_cache_capacity",
    "log_build_config_and_suggestion",
    "log_cache_capacity",
    # 历史上 disk_cache 顶部 import 后透传给外部（仅此处保留 re-export 以兼容旧路径）。
    "DecodedCacheError",
    "DecodedCacheSchemaError",
    "DecodedCacheValidationError",
    "plan_strict_shard_ranges",
]
