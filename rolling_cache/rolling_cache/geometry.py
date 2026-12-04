"""共享常量、异常与纯规划/工具函数。

本模块是解码缓存子系统的**无依赖基底**，只包含：

- 模块级常量（shard/rolling 几何默认值），
- 异常层级，
- 用于 shard/window/pool 规划与字节统计的纯函数，
- 轻量的原子 JSON 读写辅助。

除上述辅助外，它不含 I/O 状态、也不含触碰文件系统的类，因此
``disk_cache`` / ``rolling_cache`` / ``sample_source`` 都从本模块导入，
且不会产生循环依赖。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

PREPROCESS_VERSION = 1
DEFAULT_FRAMES_PER_SHARD = 32768
DEFAULT_OPEN_SHARD_CACHE_SIZE = 8
DEFAULT_CAPACITY_SAFETY_FACTOR = 1.2
DEFAULT_BUILD_WORKERS = 48
DEFAULT_WRITE_CONCURRENCY = 3
SHARD_NAME_PATTERN = "shard-{shard_id:06d}.dat"

# Rolling 解码缓存的几何默认值（由 rolling_cache.py 消费）。
ROLLING_NUM_LOADERS = 16
ROLLING_WINDOW_SIZE = 4096
ROLLING_POOL_SIZE = ROLLING_NUM_LOADERS * ROLLING_WINDOW_SIZE
ROLLING_POOL_SLOTS = 2
SHARD_LAYOUT_STRICT = "strict"
INTERNAL_PROGRESS_INTERVAL = 64


class DecodedCacheError(RuntimeError):
    """解码缓存异常的基类。"""


class DecodedCacheSchemaError(DecodedCacheError):
    """现有缓存 schema 与请求的数据集 schema 不匹配。"""


class DecodedCacheValidationError(DecodedCacheError):
    """现有缓存不完整或已损坏。"""


class DecodedCacheCapacityError(DecodedCacheError):
    """缓存文件系统剩余空间不足。"""


class DecodedCacheConfigurationError(DecodedCacheError):
    """请求的解码缓存 / rolling 布局无效。"""


# --------------------------------------------------------------------------
# 小型辅助
# --------------------------------------------------------------------------


def cache_fingerprint(dataset_path: str | Path) -> str:
    resolved = str(Path(dataset_path).expanduser().resolve(strict=False))
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]


def shard_file_name(shard_id: int) -> str:
    return SHARD_NAME_PATTERN.format(shard_id=shard_id)


def human_bytes(value: int | float) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if size < 1024.0 or unit == "PiB":
            return f"{size:.2f}{unit}"
        size /= 1024.0
    return f"{size:.2f}PiB"


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except FileNotFoundError:
                pass
        dirs[:] = [name for name in dirs if not (Path(root) / name).is_symlink()]
    return total


# --------------------------------------------------------------------------
# 几何规划（纯函数，无状态）
# --------------------------------------------------------------------------


def plan_strict_shard_ranges(num_frames: int, frames_per_shard: int) -> list[list[int]]:
    """为 rolling 解码缓存模式规划定长物理分片。

    除最后一个分片外，每个分片恰好包含 ``frames_per_shard`` 帧。分片允许跨越
    episode 边界；唯一的变长分片是当 ``num_frames`` 不能被 ``frames_per_shard``
    整除时的尾部分片。
    """
    if num_frames <= 0:
        return []
    if frames_per_shard <= 0:
        raise DecodedCacheConfigurationError(
            f"frames_per_shard must be positive, got {frames_per_shard}"
        )

    full_shards = num_frames // frames_per_shard
    ranges = [
        [index * frames_per_shard, (index + 1) * frames_per_shard]
        for index in range(full_shards)
    ]
    remainder = num_frames - full_shards * frames_per_shard
    if remainder:
        ranges.append([full_shards * frames_per_shard, num_frames])
    return ranges


def plan_strict_windows(
    shard_ranges: list[list[int]],
    window_size: int = ROLLING_WINDOW_SIZE,
) -> list[dict]:
    """把 strict 分片范围切分成窗口（window）。

    窗口永远不会跨越物理分片。除最后一个分片的最后一个窗口外，每个窗口恰好
    有 ``window_size`` 帧；最后一个窗口可能较短。

    返回每个窗口对应的字典列表::

        {
            "window_id": int,
            "shard_id": int,
            "global_start": int,
            "global_end": int,
            "length": int,
            "source_start": int,   # 在 shard memmap 内的偏移
        }
    """
    if window_size <= 0:
        raise DecodedCacheConfigurationError(f"window_size must be positive, got {window_size}")

    windows: list[dict] = []
    window_id = 0
    for shard_id, (shard_start, shard_end) in enumerate(shard_ranges):
        for window_start in range(shard_start, shard_end, window_size):
            window_end = min(window_start + window_size, shard_end)
            windows.append(
                {
                    "window_id": window_id,
                    "shard_id": shard_id,
                    "global_start": int(window_start),
                    "global_end": int(window_end),
                    "length": int(window_end - window_start),
                    "source_start": int(window_start - shard_start),
                }
            )
            window_id += 1
    return windows


def validate_rolling_geometry(
    frames_per_shard: int,
    batch_size: int,
    world_size: int,
    *,
    window_size: int = ROLLING_WINDOW_SIZE,
    num_loaders: int = ROLLING_NUM_LOADERS,
) -> None:
    """校验固定的滚动池几何约束，违反时抛出异常。

    期望调用方在异常时终止而非静默回退，因为「看似合法却静默回退」比早失败更危险。
    """
    messages = []
    if window_size <= 0:
        messages.append(f"window_size={window_size} must be positive")
    if frames_per_shard <= 0:
        messages.append(f"frames_per_shard={frames_per_shard} must be positive")
    if batch_size <= 0:
        messages.append(f"batch_size={batch_size} must be positive")
    if world_size <= 0:
        messages.append(f"world_size={world_size} must be positive")
    if messages:
        raise DecodedCacheConfigurationError(
            "Invalid rolling decoded-cache geometry: " + "; ".join(messages)
        )

    if frames_per_shard % window_size != 0:
        messages.append(
            f"frames_per_shard={frames_per_shard} must be an integer multiple of "
            f"window_size={window_size} (remainder={frames_per_shard % window_size})"
        )
    if window_size <= batch_size:
        messages.append(
            f"window_size={window_size} must be greater than per-rank batch_size={batch_size}"
        )
    if window_size > frames_per_shard:
        messages.append(
            f"window_size={window_size} must not exceed frames_per_shard={frames_per_shard}"
        )

    global_batch_size = batch_size * world_size
    pool_size = num_loaders * window_size
    if pool_size % global_batch_size != 0:
        messages.append(
            f"pool_size={pool_size} (num_loaders={num_loaders} * window_size={window_size}) "
            f"must be an integer multiple of effective batch_size={global_batch_size} "
            f"(batch_size={batch_size} * world_size={world_size})"
        )

    if messages:
        raise DecodedCacheConfigurationError(
            "Invalid rolling decoded-cache geometry: " + "; ".join(messages)
        )


def rolling_effective_batch_size(batch_size: int, world_size: int) -> int:
    """返回滚动池使用的单机有效全局 batch 大小。"""
    return int(batch_size) * int(world_size)


def plan_rolling_pools(
    windows: list[dict],
    num_loaders: int = ROLLING_NUM_LOADERS,
) -> list[list[dict]]:
    """把按 epoch shuffle 后的窗口顺序分组为定长 loader 池。

    调用方负责对 ``windows`` 做 shuffle。最后一个池可能包含少于 ``num_loaders``
    个窗口，也可能包含较短的最后一个窗口；这两种情况都是合法的。
    """
    if num_loaders <= 0:
        raise DecodedCacheConfigurationError(f"num_loaders must be positive, got {num_loaders}")
    return [windows[offset : offset + num_loaders] for offset in range(0, len(windows), num_loaders)]


# --------------------------------------------------------------------------
# 自动推导（环境已知时，给出一组合法且尽量优的滚动几何）
# --------------------------------------------------------------------------


def suggest_rolling_geometry(
    batch_size: int,
    world_size: int,
    *,
    bytes_per_frame: int,
    shm_available_bytes: int,
    pool_slots: int = ROLLING_POOL_SLOTS,
    safety_factor: float = 0.8,
    num_frames: int | None = None,
    target_window: int | None = None,
    target_num_loaders: int | None = None,
    frames_per_shard: int | None = None,
    max_frames_per_shard: int | None = None,
    target_shm_usage_ratio: float | None = None,
) -> dict:
    """根据已知环境推导一组合法且尽量优的滚动池几何。

    输入「每帧字节 + /dev/shm 可用字节 + batch/world_size」，返回满足
    :func:`validate_rolling_geometry` 全部硬约束、且内存占用贴合 shm 的配置。
    这是 `docs/参数调整指南.md` 中推导步骤的代码化实现。

    参数：
        batch_size: 每 rank 的 batch 大小。
        world_size: 有效全局 batch 的 rank 数（本项目强制单机，通常 = 本机卡数）。
        bytes_per_frame: 每帧解码后的总字节数（``Σ field_frame_bytes(field_specs)``）。
        shm_available_bytes: ``/dev/shm`` 上可用字节数（``psutil.disk_usage(mount).free``）。
        pool_slots: slot 数（固定为 2，一般无需改）。
        safety_factor: shm 占用安全系数，与运行时 ``_check_shm_capacity`` 一致（默认 0.8）。
        num_frames: 可选，数据集帧数；用于避免 frames_per_shard 远大于数据集。
        target_window: 可选，期望的 window_size；固定 shard 时选择其合法约数。
        target_num_loaders: 可选，期望的 num_loaders（受 shm 上界约束，超了会被下调）。
        frames_per_shard: 可选，**固定**的分片大小（构建解码缓存时已确定，不可改变）。
            window_size 必须满足 ``window_size ≤ frames_per_shard`` 且
            ``frames_per_shard % window_size == 0``；建议输出的 ``frames_per_shard``
            恒等于该值。这是「缓存已构建、分片已锁定」场景的正确用法。
        max_frames_per_shard: 可选，frames_per_shard 硬上限（会向下对齐到 window_size
            的倍数）；仅用于限制单 shard 磁盘大小（避免大 shard 构建/flush 过慢）。
            None 表示不限制。若与 ``frames_per_shard`` 同时提供，取更严格者。
        target_shm_usage_ratio: 可选，滚动池期望占用的 shm 比例（0<r≤1）。设了非 None
            时，推导会**优先用满 shm**（尽量把 num_loaders×window_size 做满），而非
            贴合 target_window/target_num_loaders；constraint 仍全部满足。

    返回：
        dict，含 ``window_size`` / ``num_loaders`` / ``frames_per_shard`` /
        ``pool_bytes`` / ``shm_used_bytes`` / ``shm_usage_ratio``。

    抛出：
        DecodedCacheConfigurationError：在给定资源内无法凑出合法配置（shm 太小）。
    """
    batch_size = int(batch_size)
    world_size = int(world_size)
    if batch_size <= 0 or world_size <= 0:
        raise DecodedCacheConfigurationError(
            f"batch_size={batch_size} 与 world_size={world_size} 必须为正"
        )
    if bytes_per_frame <= 0:
        raise DecodedCacheConfigurationError(
            f"bytes_per_frame={bytes_per_frame} 必须为正"
        )
    if shm_available_bytes <= 0:
        raise DecodedCacheConfigurationError(
            f"shm_available_bytes={shm_available_bytes} 必须为正"
        )
    pool_slots = max(1, int(pool_slots))

    effective_batch = rolling_effective_batch_size(batch_size, world_size)

    # 第 1 步：窗口须大于每 rank batch 且整除固定 shard；全局 batch 约束作用于整个池。
    if target_window is not None:
        window_size = int(target_window)
    else:
        window_size = ROLLING_WINDOW_SIZE
    use_full_shm = target_shm_usage_ratio is not None and 0 < target_shm_usage_ratio <= 1
    planning_ratio = float(target_shm_usage_ratio) if use_full_shm else safety_factor
    planning_budget = int(shm_available_bytes * planning_ratio)
    target_loaders = target_num_loaders if target_num_loaders is not None else ROLLING_NUM_LOADERS
    if frames_per_shard is not None and frames_per_shard > 0:
        window_cap = min(int(frames_per_shard), max_frames_per_shard or frames_per_shard)
        window_candidates = [
            size for size in range(batch_size + 1, int(window_cap) + 1)
            if frames_per_shard % size == 0
            and bytes_per_frame * size * pool_slots
            * (effective_batch // math.gcd(effective_batch, size)) <= planning_budget
            and (use_full_shm or effective_batch // math.gcd(effective_batch, size) <= target_loaders)
        ]
        if not window_candidates:
            raise DecodedCacheConfigurationError(
                f"No valid window for fixed shard={frames_per_shard}, batch={batch_size}, "
                f"world_size={world_size}, shm_budget={planning_budget}, loaders={target_loaders}"
            )
        window_size = min(window_candidates, key=lambda size: (abs(size - window_size), size))
    else:
        window_size = max(window_size, batch_size + 1)
        window_size = ((window_size + effective_batch - 1) // effective_batch) * effective_batch

    # 若指定了「用满 shm」目标，则优先把 window_size 顶到 frames_per_shard 上限
    # （window_size ≤ frames_per_shard），使预取深度最大化，再反推 num_loaders 装满 shm。
    if use_full_shm:
        shm_budget = planning_budget
        # window_size 上限 = 固定的 frames_per_shard（window_size ≤ frames_per_shard 是硬约束）。
        # 优先把 window_size 顶到该上限（预取深度最大化），再反推 num_loaders 装满 shm。
        # 注意：frames_per_shard 在构建缓存时已确定（不可改变），这里只把它当作
        # window_size 的上限，**不会反过来**去改 frames_per_shard。
        if frames_per_shard is not None and frames_per_shard > 0:
            w_cap = int(frames_per_shard)
        elif max_frames_per_shard is not None and max_frames_per_shard > 0:
            w_cap = int(max_frames_per_shard)
        else:
            w_cap = window_size
        # 固定 shard 时只能选择合法约数；由 loader 数量对齐全局 batch。
        if frames_per_shard is not None and frames_per_shard > 0:
            w_cap = max(window_candidates)
        else:
            w_cap = max(effective_batch, (w_cap // effective_batch) * effective_batch)
        # 用满 shm：window_size 主动放大到 w_cap（而非被动压回）。
        window_size = w_cap
        # 反推 num_loaders 使 pool 尽量贴近 shm_budget。
        per_loader_bytes = bytes_per_frame * window_size * pool_slots
        loader_step = effective_batch // math.gcd(effective_batch, window_size)
        num_loaders = (shm_budget // per_loader_bytes // loader_step) * loader_step
    else:
        # 第 2 步：由 shm 上界反推 num_loaders 上限。
        #   shm 占用 = bytes_per_frame × num_loaders × window_size × pool_slots
        #   ≤ shm_available_bytes × safety_factor
        max_loaders_by_shm = int(
            (shm_available_bytes * safety_factor) // (bytes_per_frame * window_size * pool_slots)
        )
        if max_loaders_by_shm < 1:
            # window_size 太大了，放不下哪怕一个 loader；尝试减小 window_size 到最小合法值。
            min_window = effective_batch * max(1, (batch_size // effective_batch) + 1)
            if min_window > window_size:
                window_size = min_window
                max_loaders_by_shm = int(
                    (shm_available_bytes * safety_factor)
                    // (bytes_per_frame * window_size * pool_slots)
                )

        if max_loaders_by_shm < 1:
            raise DecodedCacheConfigurationError(
                "给定的 /dev/shm 空间无法容纳哪怕一个最小滚动窗口："
                f"bytes_per_frame={bytes_per_frame}, shm_available_bytes={shm_available_bytes}, "
                f"effective_batch={effective_batch}"
            )

        num_loaders = min(int(target_loaders), max_loaders_by_shm)
        num_loaders = max(1, num_loaders)

    # 第 3 步：定 frames_per_shard。
    # 若调用方传入固定的 frames_per_shard（缓存已构建、分片已锁定），则原样采用，
    # 不加任何推导/调整（满足约束①：须为 window_size 的整数倍，否则下方自检会报错）。
    if frames_per_shard is not None and frames_per_shard > 0:
        frames_per_shard = int(frames_per_shard)
    else:
        # 否则推导 frames_per_shard = window_size × k（满足约束①）。
        # k 使 frames_per_shard 落在合理量级：默认对齐到 DEFAULT_FRAMES_PER_SHARD。
        k = max(1, int(round(DEFAULT_FRAMES_PER_SHARD / window_size)))
        frames_per_shard = window_size * k
        if num_frames is not None and num_frames > 0:
            # 若数据集小于一个 shard，则不放大 k，减少尾片浪费。
            if frames_per_shard > num_frames and k > 1:
                frames_per_shard = window_size
        # 单 shard 磁盘大小上限：向下对齐到 window_size 的倍数（约束①），且至少一个 window。
        # 避免推荐出大 shard（如 32768 帧 ≈ 数十 GB）导致构建/flush 过慢。
        if max_frames_per_shard is not None and max_frames_per_shard > 0:
            cap = int(max_frames_per_shard)
            cap_k = max(1, cap // window_size)
            if frames_per_shard > cap_k * window_size:
                frames_per_shard = cap_k * window_size
        # 「用满 shm」模式下，frames_per_shard 收敛到 window_size（k=1），避免大 shard。
        if use_full_shm:
            frames_per_shard = window_size

    # 第 4 步：自检 + 回退（降 num_loaders 不破坏约束②，且更省 shm）。
    while num_loaders >= 1:
        try:
            validate_rolling_geometry(
                frames_per_shard,
                batch_size,
                world_size,
                window_size=window_size,
                num_loaders=num_loaders,
            )
            break
        except DecodedCacheConfigurationError:
            num_loaders -= 1

    if num_loaders < 1:
        raise DecodedCacheConfigurationError(
            "无法在给定资源内凑出合法几何；请增大 shm 或减小 batch_size/bytes_per_frame"
        )

    pool_bytes = bytes_per_frame * num_loaders * window_size
    shm_used_bytes = pool_bytes * pool_slots
    return {
        "window_size": window_size,
        "num_loaders": num_loaders,
        "frames_per_shard": frames_per_shard,
        "pool_capacity": num_loaders * window_size,
        "pool_bytes": pool_bytes,
        "shm_used_bytes": shm_used_bytes,
        "shm_usage_ratio": (shm_used_bytes / shm_available_bytes) if shm_available_bytes else 0.0,
    }


# --------------------------------------------------------------------------
# 字节统计
# --------------------------------------------------------------------------


def field_frame_bytes(field_spec: dict) -> int:
    shape = tuple(field_spec["frame_shape"])
    dtype = np.dtype(field_spec["dtype"])
    return math.prod(shape) * dtype.itemsize


def total_cache_bytes(field_specs: dict, num_frames: int) -> int:
    return sum(field_frame_bytes(spec) * num_frames for spec in field_specs.values())


def shard_expected_bytes(field_specs: dict, start_idx: int, end_idx: int) -> dict[str, int]:
    return {
        key: field_frame_bytes(spec) * (end_idx - start_idx) for key, spec in field_specs.items()
    }


# --------------------------------------------------------------------------
# 原子 JSON 辅助
# --------------------------------------------------------------------------


def _json_write(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def _json_read(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)
