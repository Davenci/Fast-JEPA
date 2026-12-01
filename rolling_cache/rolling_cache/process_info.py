"""rolling_cache 的进程/worker 身份解析与启动期配置建议（纯诊断/规划工具）。

这些函数只参与「启动前」的身份判定、日志与建议打印，不参与运行时 pool 循环，
故从 ``rolling_cache.py`` 拆出以缩短主文件。均通过 ``rolling_cache.py`` 再导出，
保持旧的 ``from rolling_cache.rolling_cache import ...`` 路径不变。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from rolling_cache.errors import (
    RollingDecodedCacheError,
    RollingMultiNodeError,
)

log = logging.getLogger(__name__)

_DEFAULT_SHM_MOUNT = Path("/dev/shm")


def _nearest_existing_mount(path: Path) -> str:
    candidate = Path(path)
    while candidate and not candidate.exists():
        candidate = candidate.parent
    return str(candidate or _DEFAULT_SHM_MOUNT)


def _fmt_bytes(n: int) -> str:
    """把字节数格式化为易读字符串（GiB/MiB/KiB），用于配置建议打印。"""
    n = int(n)
    if n >= 1024**3:
        return f"{n / 1024**3:.2f}GiB"
    if n >= 1024**2:
        return f"{n / 1024**2:.2f}MiB"
    if n >= 1024:
        return f"{n / 1024:.2f}KiB"
    return f"{n}B"


def _worker_info() -> tuple[int, int]:
    """解析当前进程在 DataLoader 中的 worker 身份，返回 ``(worker_id, num_workers)``。

    只有在 DataLoader worker 子进程内（即 ``__iter__`` / ``iter_epoch_batches`` 运行
    时）``get_worker_info()`` 才非空；主线程（``num_workers==0``）或 reader 构造阶段
    会返回 ``(0, 1)``，此时调用方不能据此判断真实的 worker 数。
    """
    try:
        from torch.utils.data import get_worker_info
    except ImportError:
        return 0, 1
    info = get_worker_info()
    if info is None:
        return 0, 1
    return int(info.id), int(info.num_workers)


def _is_producer_worker() -> bool:
    """判断当前进程是否应为本 rank 的 rolling pool producer。

    DataLoader 用 ``num_workers>0`` 时会在每个 rank 进程内 fork 出 N 个 worker
    子进程，它们都继承 rank 进程的 ``RANK/LOCAL_RANK`` 环境变量。若每个 worker 都
    跑 producer，会并发写同一个 /dev/shm slot 造成竞态。因此约定：

    - ``num_workers == 0``：``__iter__`` 在主线程跑，主线程即 producer → True。
    - ``num_workers > 0``：只让 ``worker_info.id == 0`` 的 worker 当 producer，
      其余 worker 只消费 → ``worker_info.id == 0`` 时 True。

    无 torch 环境下（纯规划辅助）退化为 True（不额外限制）。
    """
    try:
        from torch.utils.data import get_worker_info
    except ImportError:
        return True
    info = get_worker_info()
    if info is None:
        # 主线程（num_workers==0 或 IterableDataset 不在 worker 里迭代）。
        return True
    return int(info.id) == 0


def _is_init_owner(*, in_dataloader_worker: bool | None = None) -> bool:
    """判断当前进程是否应负责 rolling 的本地初始化（清理 /dev/shm、建布局）。

    与 producer 同权：只由 rank0（``is_main_process``）下的 worker0（或 num_workers==0
    时的主线程）执行初始化，避免同一 rank 的多个 DataLoader worker 并发清理/创建
    ``/dev/shm`` 布局。调用方需自行限定 ``is_main_process``（rank）。

    ``in_dataloader_worker`` 允许调用方显式声明身份（例如已知当前处于 fork 出来的
    DataLoader worker 中），避免依赖 ``get_worker_info()`` 的隐式语义。
    """
    if in_dataloader_worker is not None and not in_dataloader_worker:
        return False
    return _is_producer_worker()


def resolve_rolling_process_info(
    *,
    world_size: int | None = None,
    rank: int | None = None,
    local_world_size: int | None = None,
    local_rank: int | None = None,
    is_main_process: bool | None = None,
) -> dict:
    """解析单机分布式身份。

    显式传入的值优先级最高，其次是 torch 分布式，再其次是标准 torchrun 环境变量。
    ``torch`` 惰性导入，因此纯规划辅助在未安装 torch 时也能使用。
    """
    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = int(torch.distributed.get_world_size()) if world_size is None else world_size
        rank = int(torch.distributed.get_rank()) if rank is None else rank

    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if rank is None:
        rank = int(os.environ.get("RANK", "0") or "0")
    if local_world_size is None:
        local_world_size = int(
            os.environ.get("LOCAL_WORLD_SIZE", str(world_size)) or str(world_size)
        )
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)) or str(rank))

    world_size = int(world_size)
    rank = int(rank)
    local_world_size = int(local_world_size)
    local_rank = int(local_rank)
    if world_size != local_world_size:
        raise RollingMultiNodeError(
            "rolling decoded cache supports single-node multi-GPU only: "
            f"world_size={world_size}, local_world_size={local_world_size}"
        )
    if not (0 <= local_rank < local_world_size) or not (0 <= rank < world_size):
        raise RollingDecodedCacheError(
            f"invalid distributed identity rank={rank}/{world_size}, "
            f"local_rank={local_rank}/{local_world_size}"
        )

    return {
        "world_size": world_size,
        "rank": rank,
        "local_world_size": local_world_size,
        "local_rank": local_rank,
        "is_main_process": bool(local_rank == 0 if is_main_process is None else is_main_process),
    }


def print_rolling_config_suggestion(
    disk_reader,
    batch_size: int,
    world_size: int,
    *,
    window_size: int,
    num_loaders: int,
    shm_root: str | Path | None = None,
) -> dict:
    """根据当前配置推导并在启动时打印推荐的滚动池配置（英文）。

    基于当前 ``batch_size`` / ``world_size`` / 每帧字节 / ``/dev/shm`` 可用空间，
    调用 :func:`suggest_rolling_geometry` 求出一组合法且尽量优的
    ``(window_size, num_loaders, frames_per_shard)``，并在终端打印英文建议。
    这只做启动时的提示，**不会覆盖**当前实际使用的参数。

    返回建议的配置 dict（仅供打印/人工参考）。
    """
    from rolling_cache.geometry import field_frame_bytes, suggest_rolling_geometry

    bytes_per_frame = sum(field_frame_bytes(spec) for spec in disk_reader.field_specs.values())

    import psutil

    mount = _nearest_existing_mount(shm_root) if shm_root is not None else "/dev/shm"
    try:
        shm_free_bytes = int(psutil.disk_usage(mount).free)
    except OSError:
        shm_free_bytes = 0

    if bytes_per_frame <= 0 or shm_free_bytes <= 0:
        log.info(
            "rolling-cache: skip config suggestion "
            "(bytes_per_frame=%d, shm_free=%d)",
            bytes_per_frame,
            shm_free_bytes,
        )
        # 直接 print 到 stdout，确保 loguru-only 环境下可见。
        print(
            f"rolling-cache: skip config suggestion "
            f"(bytes_per_frame={bytes_per_frame}, shm_free={shm_free_bytes})",
            flush=True,
        )
        return {}

    # 结合当前配置推导：target_window/target_num_loaders 让建议在「当前值附近」微调，
    # 而非从 4096/16/32768 的默认量级重启炉灶；num_frames 让建议贴合数据集规模。
    # frames_per_shard 用「当前实际 frames_per_shard」作为**固定约束**传入
    # （分片大小在构建解码缓存时已确定、不可改变），建议只优化 window_size/num_loaders，
    # 且输出的 frames_per_shard 恒等于缓存的分片大小。
    num_frames = int(disk_reader.num_frames)
    current_frames_per_shard = int(disk_reader.manifest["frames_per_shard"])
    suggested = suggest_rolling_geometry(
        batch_size,
        world_size,
        bytes_per_frame=bytes_per_frame,
        shm_available_bytes=shm_free_bytes,
        num_frames=num_frames,
        target_window=window_size,
        target_num_loaders=num_loaders,
        frames_per_shard=current_frames_per_shard,
        target_shm_usage_ratio=0.8,  # 建议用满 /dev/shm 的 80%（与运行时安全检查一致）
    )
    num_shards_current = (num_frames + current_frames_per_shard - 1) // current_frames_per_shard
    num_shards_suggested = (
        (num_frames + suggested["frames_per_shard"] - 1) // suggested["frames_per_shard"]
        if suggested.get("frames_per_shard")
        else 0
    )
    shard_bytes_current = bytes_per_frame * current_frames_per_shard
    shard_bytes_suggested = bytes_per_frame * suggested["frames_per_shard"]
    # 当前配置的实际 shm 占用比例（pool_slots 固定为 2，与 suggest 口径一致）。
    from rolling_cache.geometry import ROLLING_POOL_SLOTS

    current_pool_bytes = bytes_per_frame * num_loaders * window_size
    current_shm_used = current_pool_bytes * ROLLING_POOL_SLOTS
    current_ratio = current_shm_used / shm_free_bytes if shm_free_bytes else 0.0
    # 打印当前配置与推荐配置（英文）。
    msg = (
        "rolling-cache config suggestion:\n"
        f"  num_frames={num_frames}\n"
        f"  current:   window_size={window_size}, num_loaders={num_loaders}, "
        f"frames_per_shard={current_frames_per_shard}, num_shards={num_shards_current}, "
        f"shard_bytes={_fmt_bytes(shard_bytes_current)}, shm_usage_ratio={current_ratio:.3f}\n"
        f"  suggested: window_size={suggested['window_size']}, "
        f"num_loaders={suggested['num_loaders']}, "
        f"frames_per_shard={suggested['frames_per_shard']}, "
        f"num_shards={num_shards_suggested}, shard_bytes={_fmt_bytes(shard_bytes_suggested)}, "
        f"shm_usage_ratio={suggested['shm_usage_ratio']}\n"
        "  (suggestion is informational only; current params are unchanged)"
    )
    log.info("%s", msg)
    # 直接 print 到 stdout，确保 loguru-only 环境下可见。
    print(msg, flush=True)
    return suggested


__all__ = [
    "_fmt_bytes",
    "_is_init_owner",
    "_is_producer_worker",
    "_nearest_existing_mount",
    "_worker_info",
    "print_rolling_config_suggestion",
    "resolve_rolling_process_info",
]
