"""磁盘缓存的容量估算、报告与构建配置建议。

这些函数只负责「估算/打印/校验容量」，不参与 shard 读写，故从 ``disk_cache.py``
拆出以缩短主文件。均通过 ``disk_cache.py`` 再导出，保持旧的
``from rolling_cache.disk_cache import ...`` 路径不变。
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

from rolling_cache.geometry import (
    DEFAULT_CAPACITY_SAFETY_FACTOR,
    DecodedCacheCapacityError,
    DecodedCacheValidationError,
    field_frame_bytes,
    human_bytes,
    shard_expected_bytes,
    shard_file_name,
    total_cache_bytes,
    _dir_size,
)

log = logging.getLogger(__name__)


def cache_capacity_report(
    cache_root: Path,
    cache_dir: Path,
    field_specs: dict,
    num_frames: int,
    shard_ranges: list[list[int]] | None = None,
    safety_factor: float = DEFAULT_CAPACITY_SAFETY_FACTOR,
) -> dict:
    import psutil

    cache_root = Path(cache_root)
    cache_dir = Path(cache_dir)
    nearest_existing = cache_root
    while nearest_existing and not nearest_existing.exists():
        nearest_existing = nearest_existing.parent
    usage = psutil.disk_usage(str(nearest_existing))
    estimated = total_cache_bytes(field_specs, num_frames)
    completed = _current_cache_completed_bytes(
        cache_dir, field_specs=field_specs if shard_ranges is not None else None,
        shard_ranges=shard_ranges,
    )
    remaining = max(estimated - completed, 0)
    required = remaining * safety_factor
    return {
        "root": str(cache_root),
        "filesystem_total": usage.total,
        "filesystem_used": usage.used,
        "filesystem_free": usage.free,
        "root_existing_cache_bytes": _dir_size(cache_root),
        "target_completed_bytes": completed,
        "target_estimated_bytes": estimated,
        "target_remaining_bytes": remaining,
        "safety_factor": safety_factor,
        "required_free_bytes": required,
    }


def _current_cache_completed_bytes(
    cache_dir: Path,
    field_specs: dict | None = None,
    shard_ranges: list[list[int]] | None = None,
) -> int:
    if not cache_dir.exists():
        return 0

    if field_specs is not None and shard_ranges is not None:
        completed = 0
        for shard_id, (start_idx, end_idx) in enumerate(shard_ranges):
            expected_sizes = shard_expected_bytes(field_specs, start_idx, end_idx)
            shard_complete = True
            shard_bytes = 0
            for key, expected_size in expected_sizes.items():
                path = cache_dir / key.replace("/", "_") / shard_file_name(shard_id)
                if not path.exists():
                    shard_complete = False
                    continue
                actual_size = path.stat().st_size
                if actual_size != expected_size:
                    raise DecodedCacheValidationError(
                        f"Invalid existing shard size for {path}: {actual_size} != {expected_size}"
                    )
                shard_bytes += expected_size
            if shard_complete:
                completed += shard_bytes
        return completed

    total = 0
    for path in cache_dir.rglob("*.dat"):
        if path.is_file():
            total += path.stat().st_size
    return total


def log_cache_capacity(report: dict) -> None:
    msg = (
        "Decoded cache capacity: root=%s total=%s used=%s free=%s existing_root_cache=%s "
        "target_completed=%s target_estimated=%s remaining=%s required(%.2fx)=%s"
    ) % (
        report["root"],
        human_bytes(report["filesystem_total"]),
        human_bytes(report["filesystem_used"]),
        human_bytes(report["filesystem_free"]),
        human_bytes(report["root_existing_cache_bytes"]),
        human_bytes(report["target_completed_bytes"]),
        human_bytes(report["target_estimated_bytes"]),
        human_bytes(report["target_remaining_bytes"]),
        report["safety_factor"],
        human_bytes(report["required_free_bytes"]),
    )
    log.info("%s", msg)
    # 直接 print 到 stdout，确保在仅配置 loguru（未配置标准 logging）的环境下可见。
    print(msg, flush=True)


def ensure_cache_capacity(report: dict) -> None:
    if report["filesystem_free"] < report["required_free_bytes"]:
        raise DecodedCacheCapacityError(
            "Insufficient free space for decoded cache: "
            f"free={human_bytes(report['filesystem_free'])}, "
            f"required={human_bytes(report['required_free_bytes'])} "
            f"(remaining={human_bytes(report['target_remaining_bytes'])} "
            f"x {report['safety_factor']})"
        )


def log_build_config_and_suggestion(
    spec: dict,
    *,
    cache_dir: Path,
    cache_build_workers: int,
    estimated_bytes: int,
) -> None:
    """构建磁盘缓存前打印配置信息与调参建议（英文）。

    配置信息：num_frames / num_shards / frames_per_shard / worker 数（含被 shard
    数截断后的实际值）/ 每帧字节 / 缓存估算大小 / 缓存目录。
    建议信息：worker 被 shard 数截断、worker 超过物理核、以及尾分片浪费时的提示。
    仅打印，不修改参数。
    """
    num_frames = int(spec["num_frames"])
    frames_per_shard = int(spec["frames_per_shard"])
    shard_ranges = spec["shard_ranges"]
    num_shards = len(shard_ranges)
    effective_workers = min(max(1, int(cache_build_workers)), num_shards)
    bytes_per_frame = sum(
        field_frame_bytes(fs) for fs in spec["fields"].values()
    )
    cpu_count = os.cpu_count() or 1

    # 单 shard 估算大小（定位大 shard flush/rename 卡顿用）。
    shard_bytes = bytes_per_frame * frames_per_shard

    lines = [
        "Decoded cache build config:",
        f"  num_frames={num_frames}",
        f"  frames_per_shard={frames_per_shard}",
        f"  num_shards={num_shards}",
        f"  cache_build_workers={cache_build_workers} (effective={effective_workers})",
        f"  bytes_per_frame={human_bytes(bytes_per_frame)}",
        f"  shard_estimated_size={human_bytes(shard_bytes)}",
        f"  estimated_cache_size={human_bytes(estimated_bytes)}",
        f"  cache_dir={cache_dir}",
    ]
    # 每个字段的单 shard 大小（按降序），便于定位 flush/rename 耗时最大的字段。
    per_field_shard = []
    for key, fs in spec["fields"].items():
        sz = field_frame_bytes(fs) * frames_per_shard
        per_field_shard.append((key, sz))
    per_field_shard.sort(key=lambda kv: kv[1], reverse=True)
    for key, sz in per_field_shard:
        lines.append(f"    shard[{key}]={human_bytes(sz)}")

    suggestions = []
    if effective_workers < cache_build_workers:
        # worker 被 shard 数截断：减小 frames_per_shard 可增加 shard 数 → 提升并行。
        target_shards = cache_build_workers
        suggested_fps = max(1, math.ceil(num_frames / target_shards))
        suggestions.append(
            f"build workers capped by shard count ({effective_workers} < "
            f"{cache_build_workers}); reduce frames_per_shard (~{suggested_fps}) "
            f"to raise parallelism"
        )
    if effective_workers > cpu_count:
        suggestions.append(
            f"effective workers {effective_workers} exceed {cpu_count} CPUs; "
            f"consider lowering cache_build_workers"
        )
    # 尾分片浪费：最后一个分片帧数显著小于 frames_per_shard 时为浪费。
    if num_shards > 1:
        last_start, last_end = shard_ranges[-1]
        last_len = last_end - last_start
        if last_len < frames_per_shard // 2:
            suggestions.append(
                f"last shard only {last_len}/{frames_per_shard} frames "
                f"({100.0 * last_len / frames_per_shard:.1f}%)"
            )
    if suggestions:
        lines.append("  suggestions:")
        for s in suggestions:
            lines.append(f"    - {s}")
        lines.append("  (suggestions are informational only; params unchanged)")

    for line in lines:
        log.info("%s", line)
        # 直接 print 到 stdout，确保在仅配置 loguru 的环境下可见。
        print(line, flush=True)


__all__ = [
    "cache_capacity_report",
    "log_cache_capacity",
    "ensure_cache_capacity",
    "log_build_config_and_suggestion",
]
