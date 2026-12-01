"""基于磁盘解码缓存的滚动 ``/dev/shm`` 池（自包含）。

磁盘缓存（``disk_cache.py``）保持为唯一真源。运行时，本地 rank-0 生产者把一个
shuffle 后的窗口序列拷贝进 ``/dev/shm`` 上两个定长 memmap slot。每个 slot 是一个
包含 ``num_loaders * window_size`` 原始解码帧的 pool；pool 随后被置换一次，并作为
完整的有效 batch 被消费。

slot 复用由一个逐 rank、逐 DataLoader worker 的 ack 协议保护：每个 worker 在真实交付
完整个 pool 后写入一个按 generation 区分作用域的 done 文件；提前结束则写 released。
rank-0 生产者在所有本地 rank 的所有 worker 都确认了先前占用该 slot 的 pool 之前，绝不会
覆写该 slot。消费者收到的是 slot 编码后的索引
（``slot_id * pool_capacity + pool_local_idx``），这使 DataLoader worker 无需共享
可变读取器状态即可解析原始帧。

本模块刻意作为后端：它不创建 ``DataLoader`` 对象，也不触碰 accelerator / HF Trainer。
训练接入方应把返回的 reader 挂到一个数据集上，并通过数据集的 ``__iter__`` 来迭代
（见 ``rolling_dataset.py``）。

仅支持单机多卡。多节点会被检测并拒绝，因为两个节点无法共享同一份 ``/dev/shm`` 文件。

本地 rank 0 在启动时会清空本次运行专属的 ``/dev/shm`` 目录，并删除默认缓存根目录下
非活动的兄弟运行目录，以避免中止的 run 累积过期的 pool 文件。

实现分层（为控制单文件体量，按内聚职责拆成多个 mixin 模块）：
- ``layout``   初始化与布局（/dev/shm 根、layout.json、slot memmap）
- ``ack``      ack 协议与 epoch 规划
- ``producer`` producer 写侧与线程生命周期
- ``errors``   滚动后端异常类型
- ``process_info`` 进程/worker 身份与配置建议
本文件保留主类（消费侧 + 生命周期）并从各模块 re-export，保持旧 import 路径不变。
"""

from __future__ import annotations

import fcntl
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

from rolling_cache._util import (
    _decode_pool_index,
    _encode_pool_index,
    _print_stall,
    worker_batch_ids,
)
from rolling_cache.ack import AckMixin
from rolling_cache.disk_cache import DiskDecodedCacheReader
from rolling_cache.errors import (
    RollingDecodedCacheError,
    RollingMultiNodeError,
    RollingPoolCapacityError,
    RollingStateError,
)
from rolling_cache.geometry import (
    ROLLING_NUM_LOADERS,
    ROLLING_POOL_SIZE,
    ROLLING_POOL_SLOTS,
    ROLLING_WINDOW_SIZE,
    SHARD_LAYOUT_STRICT,
    plan_rolling_pools,
    plan_strict_windows,
    validate_rolling_geometry,
    _json_read,
)
from rolling_cache.layout import LayoutMixin
from rolling_cache.process_info import (
    _is_producer_worker,
    _worker_info,
    print_rolling_config_suggestion,
    resolve_rolling_process_info,
)
from rolling_cache.producer import ProducerMixin

log = logging.getLogger(__name__)


class PoolFinished:
    """当前 worker 在某个 pool 中没有 batch 时 yield 的完成事件。

    非空 worker 使用 :class:`PoolBatch.is_last` 标记最后一个 batch；空 worker 没有样本
    可携带该标记，因此仍需要这个事件让数据集立即写 per-worker ack。它不应当被当作样本
    交给下游 processor。
    """

    __slots__ = ("pool_id",)

    def __init__(self, pool_id: int) -> None:
        self.pool_id = int(pool_id)

    def __repr__(self) -> str:  # pragma: no cover - 仅调试可读性
        return f"PoolFinished(pool_id={self.pool_id})"


class PoolBatch(list):
    """一个 worker 在一个 pool 中分到的编码索引 batch。

    ``is_last`` 表示这是该 worker 在当前 pool 的最后一个 batch。数据集会先把其中最后一个
    样本从 slot 完整复制并处理，再写 ack；这样即使调用方不再请求下一个生成器元素，最后
    一个 pool 的 ack 也不会丢失。
    """

    __slots__ = ("pool_id", "is_last")

    def __init__(self, pool_id: int, indices: list[int], *, is_last: bool) -> None:
        super().__init__(indices)
        self.pool_id = int(pool_id)
        self.is_last = bool(is_last)

    def __repr__(self) -> str:  # pragma: no cover - 仅调试可读性
        return (
            f"PoolBatch(pool_id={self.pool_id}, indices={list(self)!r}, "
            f"is_last={self.is_last})"
        )


class RollingDecodedCacheReader(LayoutMixin, AckMixin, ProducerMixin):
    """双 slot 滚动池，其数据源是一个 ``DiskDecodedCacheReader``。"""

    def __init__(
        self,
        disk_reader: DiskDecodedCacheReader,
        batch_size: int,
        *,
        seed: int = 42,
        shm_root: str | Path | None = None,
        num_loaders: int = ROLLING_NUM_LOADERS,
        window_size: int = ROLLING_WINDOW_SIZE,
        pool_slots: int = ROLLING_POOL_SLOTS,
        wait_timeout_s: float = 7200.0,
        stall_warn_after_s: float | None = None,
        stall_repeat_s: float | None = None,
        stall_timeout_s: float | None = None,
        world_size: int | None = None,
        rank: int | None = None,
        local_world_size: int | None = None,
        local_rank: int | None = None,
        is_main_process: bool | None = None,
        namespace: str | None = None,
    ) -> None:
        if pool_slots != ROLLING_POOL_SLOTS:
            raise RollingDecodedCacheError(
                f"rolling pool_slots is fixed to {ROLLING_POOL_SLOTS}, got {pool_slots}"
            )

        self.disk_reader = disk_reader
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.num_loaders = num_loaders
        self.window_size = window_size
        self.pool_slots = pool_slots
        self.pool_capacity = self.num_loaders * self.window_size
        self.wait_timeout_s = float(wait_timeout_s)
        # 等待超过 stall_warn_after_s 打印首次「等待中」告警，之后每隔 stall_repeat_s
        # 且 ack 集合变化时才重报（默认值可由环境变量覆盖）。默认 30s 告警 / 300s 重报。
        self.stall_warn_after_s = float(
            stall_warn_after_s
            if stall_warn_after_s is not None
            else float(os.environ.get("ROLLING_STALL_WARN_S", "30.0"))
        )
        self.stall_repeat_s = float(
            stall_repeat_s
            if stall_repeat_s is not None
            else float(os.environ.get("ROLLING_STALL_REPEAT_S", "300.0"))
        )
        # 停滞判据：ack 集合（还有谁没确认）**完全不变**超过这么多久，判定为真卡死并立即
        # 失败。它和 wait_timeout_s 是两个不同的问题——
        #   * wait_timeout_s 是单次等待的总上限，必须大到一个 pool 能被完整消费（实测
        #     ≈733s，故默认 7200s），调小会误杀正常训练；
        #   * stall_timeout_s 看的是「有没有前进」：集合只要缩小过就重新计时。
        #
        # 默认 **0（关闭）**。原因是阈值的正确量级不好定，且必须大于「一个 pool 的完整
        # 消费周期」：消费者是在 pool 的**最后一个样本**才写 ack 的
        # （rolling_dataset.py 的 is_pool_last_sample 分支），所以某个 worker 的 ack
        # 在整个 pool 内不会翻转，``unchanged`` 天然 ≈ 一个 pool 的消费时长
        # （实测 733s，且随 num_loaders/window_size/每 pool 步数/冷热缓存而变）。
        # 固定值只能覆盖标定过的那一档配置，配快了就误杀、配慢了则失去意义，
        # 因此默认不开，需要用的人按自己测得的 pool 周期显式给一个足够大的值。
        self.stall_timeout_s = float(
            0.0 if stall_timeout_s is None else stall_timeout_s
        )

        process_info = resolve_rolling_process_info(
            world_size=world_size,
            rank=rank,
            local_world_size=local_world_size,
            local_rank=local_rank,
            is_main_process=is_main_process,
        )
        self.world_size = process_info["world_size"]
        self.rank = process_info["rank"]
        self.local_world_size = process_info["local_world_size"]
        self.local_rank = process_info["local_rank"]
        self.is_main_process = process_info["is_main_process"]

        validate_rolling_geometry(
            disk_reader.manifest["frames_per_shard"],
            self.batch_size,
            self.local_world_size,
            window_size=self.window_size,
            num_loaders=self.num_loaders,
        )
        self.effective_batch_size = self.batch_size * self.local_world_size

        # 启动时（仅主进程）根据当前配置推导并打印推荐配置（纯提示，不改参数）。
        if self.is_main_process:
            print_rolling_config_suggestion(
                disk_reader,
                self.batch_size,
                self.local_world_size,
                window_size=self.window_size,
                num_loaders=self.num_loaders,
                shm_root=shm_root,
            )

        if disk_reader.manifest.get("shard_layout", SHARD_LAYOUT_STRICT) != SHARD_LAYOUT_STRICT:
            raise RollingDecodedCacheError(
                "rolling decoded cache requires strict fixed-size disk shards, got "
                f"shard_layout={disk_reader.manifest.get('shard_layout')!r}; rebuild the cache"
            )

        self._windows = plan_strict_windows(disk_reader.shard_ranges, self.window_size)
        # 每个 epoch 的 window 数不变，因此 pool 数也是 run 级固定值。generation 必须使用
        # 固定 stride，不能由某次调用临时传入的 num_pools 决定，否则跨 epoch 等待会引用
        # 到错误的 ack 目录。
        self._generation_stride = max(
            1, len(plan_rolling_pools(self._windows, self.num_loaders))
        )
        self._shm_root = self._resolve_shm_root(shm_root, namespace)
        self._layout = None
        self._slot_arrays: dict[int, dict[str, np.memmap]] = {}
        self._slot_lock_files: dict[int, object] = {}
        self._init_lock_file = None
        self._initialized = False
        self._producer_thread: threading.Thread | None = None
        self._producer_cancel: threading.Event | None = None
        self._producer_epoch: int | None = None
        self._producer_error: BaseException | None = None
        # 永久关闭信号只由 close() 设置，不再在 epoch 结束时 set/clear。每个 producer 使用
        # 独立的 _producer_cancel，避免旧线程在下一 epoch clear Event 后“复活”。
        self._producer_stop = threading.Event()
        self._run_lock_file = None
        self._first_epoch: int | None = None
        self._last_consumer_epoch: int | None = None

    @property
    def cache_dir(self) -> Path:
        return self._shm_root

    def initialize(self) -> None:
        """在 fork DataLoader worker 前准备共享布局，避免 worker 启动次序清理竞态。"""
        self._initialize()

    def _wait_for_ready(self, pool_id: int, epoch: int, num_pools: int) -> dict:
        slot_id = pool_id % self.pool_slots
        expected_generation = self._generation(epoch, pool_id, num_pools)
        deadline = time.monotonic() + self.wait_timeout_s
        path = self._slot_meta_path(slot_id)
        t0 = time.monotonic()
        last_log = 0.0
        last_state = None
        last_mismatch = None
        while True:
            if self._producer_error is not None:
                raise self._producer_error
            if self._stop_requested():
                # reader 已在别处关闭：producer 不会再发布这个 pool，直接失败而不是
                # 空等到 wait_timeout_s（默认 7200s）把收尾拖成「训练卡住」。
                raise RollingStateError(
                    "rolling reader was closed while waiting for pool "
                    f"epoch={epoch} pool_id={pool_id} slot={slot_id}"
                )
            if path.is_file():
                try:
                    meta = _json_read(path)
                    if int(meta.get("generation", -1)) == expected_generation:
                        return meta
                    last_mismatch = meta
                except (OSError, ValueError):
                    pass
            now = time.monotonic()
            if now - t0 >= self.stall_warn_after_s:
                state_key = (
                    int(last_mismatch.get("generation", -1)) if last_mismatch is not None else None
                )
                if state_key != last_state and now - last_log >= self.stall_repeat_s:
                    last_log = now
                    last_state = state_key
                    _print_stall(
                        "wait_ready",
                        f"epoch={epoch} pool_id={pool_id} slot={slot_id} "
                        f"expected_generation={expected_generation} "
                        f"elapsed={now - t0:.0f}s last_meta_generation={state_key}",
                    )
            if now >= deadline:
                raise RollingStateError(
                    "Timed out waiting for rolling pool "
                    f"epoch={epoch} pool_id={pool_id} slot={slot_id}; "
                    f"last_meta={last_mismatch} producer_error={self._producer_error!r}"
                )
            time.sleep(0.02)

    def iter_epoch_batches(self, epoch: int):
        """为某个 epoch 逐个产出当前 worker 的「slot 编码索引」batch。

        仅当当前 worker 在某个 pool 中没有 batch 时，才产出 :class:`PoolFinished` 边界事件；
        有 batch 的 worker 使用 :class:`PoolBatch.is_last` 标记自己的最后一个 batch。

        每个样本 batch 是一个 ``batch_size`` 个整数的列表，每个整数的形式是
        ``slot_id * pool_capacity + pool_local_idx``。最后一个 pool 可能包含较短的窗口，
        因此有效样本更少；其中无法组成完整有效 batch 的尾部样本会被有意丢弃。

        多 DataLoader worker 下，每个 worker 用 ``worker_id`` 在 ``batch_id`` 维做 stride
        分片（``batch_id ≡ worker_id (mod num_workers)``），因此同一 rank 的多个 worker
        只消费互不重叠的 batch，不重复。worker 数在**运行时**通过 ``_worker_info()`` 获取。
        """
        self._initialize()
        epoch = int(epoch)
        pools = self._plan_epoch(epoch)
        if not pools:
            return

        worker_id, num_workers = _worker_info()
        num_pools = len(pools)
        # 低频进度：每个 epoch 各 worker 只打印一次「开始消费」，便于确认跨 epoch 与
        # 各 worker 的 pool 覆盖；不刷屏（每 epoch 每个 worker 1 行）。
        print(
            f"[rolling][epoch] rank={self.local_rank} worker={worker_id} "
            f"epoch={epoch} start consume num_pools={num_pools}",
            flush=True,
        )
        producer_thread: threading.Thread | None = None
        producer_cancel: threading.Event | None = None
        # producer 只在「rank-0 且（DataLoader 主线程 或 worker_id==0 的 worker 子进程）」
        # 时启动。DataLoader 用 num_workers>0 时会在每个 rank 进程内再 fork N 个 worker
        # 子进程，这些 worker 都继承 rank 进程的环境变量（RANK/LOCAL_RANK 相同），若每个
        # worker 都跑 producer，会变成 N 个 producer 并发写同一个 /dev/shm slot 导致竞态。
        # 约定：每个 rank 只让「worker_id==0」（或 num_workers==0 时的主线程）负责生产，
        # 其余 worker 与 rank>0 只消费（_wait_for_ready）。
        can_produce = self.is_main_process and _is_producer_worker()
        if can_produce:
            # 不要在这里清掉上一轮 producer 的异常。若 producer 已经失败，清除错误会让
            # 下一轮重新启动并把真正的根因变成“等待 meta 超时”。正常完成的 producer
            # 不会设置 _producer_error，因此无需先行清理。
            producer_thread, producer_cancel = self._start_producer(
                epoch,
                pools,
                num_workers,
            )

        completed = False
        try:
            for pool_id in range(num_pools):
                # pool 的有效 batch 数完全由静态规划决定。当前 worker 若在这个 pool 没有
                # batch，就不需要等 slot ready：它不会读取 slot，可以立即确认并继续。尤其
                # 当 num_batches < num_workers 时，这能让空 worker 尽快返回 StopIteration，
                # 避免 PyTorch 按 worker 顺序取结果时阻塞有数据 worker 的后续任务。
                planned_num_batches = (
                    sum(int(window["length"]) for window in pools[pool_id])
                    // self.effective_batch_size
                )
                batch_ids = worker_batch_ids(planned_num_batches, worker_id, num_workers)
                if not batch_ids:
                    yield PoolFinished(pool_id)
                    continue

                meta = self._wait_for_ready(pool_id, epoch, num_pools)
                slot_id = pool_id % self.pool_slots
                valid = int(meta["valid"])
                if int(meta["num_batches"]) != planned_num_batches:
                    raise RollingStateError(
                        "rolling pool batch count changed after planning: "
                        f"epoch={epoch} pool_id={pool_id} "
                        f"planned={planned_num_batches} published={meta['num_batches']}"
                    )
                permutation = np.memmap(
                    self._perm_path(slot_id), dtype=np.int64, mode="r", shape=(valid,)
                )
                for batch_index, batch_id in enumerate(batch_ids):
                    start = batch_id * self.effective_batch_size
                    start += self.local_rank * self.batch_size
                    indices = [
                        _encode_pool_index(
                            slot_id, int(permutation[start + i]), self.pool_capacity
                        )
                        for i in range(self.batch_size)
                    ]
                    # 用 PoolBatch 携带“本 worker 的最后一个 batch”信息。ack 不能只依赖
                    # 后续 PoolFinished 事件，因为调用方可能恰好在最后一个样本后停止 next()。
                    yield PoolBatch(
                        pool_id,
                        indices,
                        is_last=batch_index == len(batch_ids) - 1,
                    )
            completed = True
        finally:
            if producer_thread is not None:
                assert producer_cancel is not None
                self._finish_producer(
                    producer_thread,
                    producer_cancel,
                    completed=completed,
                )

    def num_epoch_batches(self, epoch: int) -> int:
        pools = self._plan_epoch(int(epoch))
        total = 0
        for pool in pools:
            valid = sum(int(window["length"]) for window in pool)
            total += valid // self.effective_batch_size
        return total

    def _read_slot_arrays(self, slot_id: int) -> dict[str, np.memmap]:
        arrays = self._slot_arrays.get(slot_id)
        if arrays is None:
            arrays = self._open_slot_arrays(slot_id, writable=False)
            self._slot_arrays[slot_id] = arrays
        return arrays

    def get_item(self, idx: int) -> dict[str, np.ndarray]:
        """为一个「slot 编码的采样索引」返回一帧原始解码缓存。

        ``idx`` 是 ``slot_id * pool_capacity + pool_local_idx``。本方法对 worker 安全，
        且不依赖消费者生成器的状态。

        注意：滚动模式目前仅支持视频的 ``delta_indices == [0]``（单帧历史）。
        若使用更大的历史窗口，下游数据集会把「编码后的 / 池内局部索引」当作全局
        数据集索引来处理。
        """
        slot_id, local = _decode_pool_index(idx, self.pool_capacity)
        if not (0 <= slot_id < self.pool_slots and 0 <= local < self.pool_capacity):
            raise IndexError(
                f"Rolling pool encoded index {idx} decodes to out-of-range "
                f"slot={slot_id}, local={local}; capacity={self.pool_capacity}"
            )
        arrays = self._read_slot_arrays(slot_id)
        return {
            key: np.ascontiguousarray(array[local]).copy() for key, array in arrays.items()
        }

    def close(self) -> None:
        # close() 是唯一会设置永久 stop 的路径；先取消当前 epoch producer，再等待它退出，
        # 防止关闭后仍有后台线程写 slot。
        #
        # 注意作用域：producer 线程通常运行在 DataLoader worker 子进程里
        # （``num_workers>0`` 且 ``worker_id==0``），主进程的 Event 只作用于本进程那份
        # 对象副本。因此这里还要落一个跨进程停止标记文件，worker 侧的 producer 通过
        # ``_stop_requested()`` 轮询它；否则主进程收尾无法停掉子进程里的 producer，
        # 它会一直等到 ``wait_timeout_s`` 超时后抛错（实测复现过）。
        self._producer_stop.set()
        try:
            self._stop_flag_path().parent.mkdir(parents=True, exist_ok=True)
            self._stop_flag_path().write_text("closed\n", encoding="utf-8")
        except OSError as error:
            log.warning("failed to write rolling producer stop flag: %s", error)
        if self._producer_cancel is not None:
            self._producer_cancel.set()
        if self._producer_thread is not None and self._producer_thread.is_alive():
            self._producer_thread.join(timeout=self.wait_timeout_s)
            if self._producer_thread.is_alive():
                log.error(
                    "Rolling producer thread is still alive after cancellation; "
                    "rolling reader will not be reusable"
                )
                return
        if self._run_lock_file is not None:
            try:
                fcntl.flock(self._run_lock_file.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._run_lock_file.close()
            except OSError:
                pass
            self._run_lock_file = None
        self._producer_thread = None
        self._producer_cancel = None
        self._producer_epoch = None
        self._producer_error = None
        for slot_id in list(self._slot_lock_files):
            try:
                fcntl.flock(self._slot_lock_files[slot_id].fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        for lock_file in self._slot_lock_files.values():
            try:
                lock_file.close()
            except OSError:
                pass
        self._slot_lock_files.clear()
        if self._init_lock_file is not None:
            try:
                self._init_lock_file.close()
            except OSError:
                pass
        self._slot_arrays.clear()
        self._initialized = False


__all__ = [
    "RollingDecodedCacheError",
    "RollingDecodedCacheReader",
    "RollingMultiNodeError",
    "RollingPoolCapacityError",
    "RollingStateError",
    "PoolBatch",
    "PoolFinished",
    "resolve_rolling_process_info",
]

if __name__ == "__main__":
    # 纯规划冒烟测试（不需要磁盘上的数据集）。
    from rolling_cache.disk_cache import (
        plan_strict_shard_ranges,
        plan_strict_windows,
        validate_rolling_geometry,
    )

    num_frames = 209_560
    fps = 32_768
    validate_rolling_geometry(fps, batch_size=512, world_size=4)
    ranges = plan_strict_shard_ranges(num_frames, fps)
    windows = plan_strict_windows(ranges, ROLLING_WINDOW_SIZE)
    pools = plan_rolling_pools(windows, ROLLING_NUM_LOADERS)
    assert len(ranges) == 7
    assert ranges[0] == [0, 32768]
    assert ranges[-1] == [196608, 209560]
    assert windows[-1]["length"] == 12952 % ROLLING_WINDOW_SIZE
    assert pools[-1][-1]["length"] == 12952 % ROLLING_WINDOW_SIZE
    full_pool_valid = sum(w["length"] for w in pools[0])
    assert full_pool_valid == ROLLING_POOL_SIZE
    assert full_pool_valid % (512 * 4) == 0
    print("rolling planner smoke test passed")
