"""RollingDecodedCacheReader 的「ack 协议 + epoch 规划」mixin。

负责跨 rank 的 per-worker ack 文件读写（done/released）、pool 覆写前的全量消费等待，
以及 epoch 规划与消费确认。这些方法依赖 ``self._shm_root`` / ``self.local_rank`` /
``self._generation()`` 等字段，通过 mixin 供主类组合。

不 import 主类，避免循环依赖。
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from rolling_cache._util import _LAYOUT_VERSION, _print_stall, log_info
from rolling_cache.errors import RollingStateError
from rolling_cache.geometry import ROLLING_POOL_SLOTS, plan_rolling_pools


class AckMixin:
    """ack 协议与 epoch 规划相关方法；由 :class:`RollingDecodedCacheReader` 组合。"""

    def _plan_epoch(self, epoch: int) -> list[list[dict]]:
        order = np.random.default_rng(self.seed + int(epoch)).permutation(len(self._windows))
        shuffled = [self._windows[int(index)] for index in order]
        return plan_rolling_pools(shuffled, self.num_loaders)

    def _generation(self, epoch: int, pool_id: int, num_pools: int | None = None) -> int:
        """返回 run 内单调且跨 epoch 稳定的 pool generation。

        ``num_pools`` 仅保留给现有调用点；真正的 stride 在 reader 构造时由固定 window
        几何算出。这样即使相邻 epoch 的 pool 数不同，也不会静默算出另一个 generation。
        """
        stride = int(getattr(self, "_generation_stride", max(1, int(num_pools or 1))))
        pool_id = int(pool_id)
        if pool_id < 0 or pool_id >= stride:
            raise RollingStateError(
                f"rolling pool_id out of range: pool_id={pool_id}, num_pools={stride}"
            )
        return int(epoch) * stride + pool_id

    def _ack_dir(self, generation: int) -> Path:
        return self._shm_root / "acks" / f"g{int(generation)}"

    def _ack_path(
        self,
        generation: int,
        rank: int | None = None,
        worker_id: int = 0,
    ) -> Path:
        target_rank = self.local_rank if rank is None else int(rank)
        return self._ack_dir(generation) / f"rank-{target_rank}.w{int(worker_id)}.done"

    def _release_path(
        self,
        generation: int,
        rank: int | None = None,
        worker_id: int = 0,
    ) -> Path:
        target_rank = self.local_rank if rank is None else int(rank)
        return self._ack_dir(generation) / f"rank-{target_rank}.w{int(worker_id)}.released"

    def _is_consumed_or_released(self, generation: int, rank: int, worker_id: int) -> bool:
        return self._ack_path(generation, rank, worker_id).is_file() or self._release_path(
            generation, rank, worker_id
        ).is_file()

    def pool_batch_plan(self, epoch: int) -> tuple[list[int], int]:
        pools = self._plan_epoch(int(epoch))
        counts = [
            sum(int(window["length"]) for window in pool) // self.effective_batch_size
            for pool in pools
        ]
        return counts, len(pools)

    def mark_pool_consumed(
        self,
        epoch: int,
        pool_id: int,
        num_pools: int,
        worker_id: int = 0,
    ) -> None:
        self._mark_consumed(int(epoch), int(pool_id), int(num_pools), int(worker_id))

    def release_unconsumed_pools(
        self,
        epoch: int,
        num_pools: int,
        completed_pool_ids: set[int] | frozenset[int],
        worker_id: int = 0,
    ) -> None:
        """释放提前结束的 consumer 对当前 epoch 的 slot 使用权。

        DataLoader 的 ``drop_last`` 或 persistent worker 重置可能让一个迭代器在最后一个
        样本后关闭。此时未完成 pool 不能伪造 ``done``，但也不能让下一 epoch 永久等待；
        ``released`` 表示该 worker 的生成器已关闭，之后不会再读取这些 pool。
        """
        completed = {int(pool_id) for pool_id in completed_pool_ids}
        for pool_id in range(int(num_pools)):
            if pool_id not in completed:
                self._mark_released(int(epoch), pool_id, int(num_pools), int(worker_id))

    def set_first_epoch(self, epoch: int) -> None:
        """记录本 reader 在当前进程实际消费的第一个 epoch。

        断点续训可能从非 0 epoch 启动；首次 epoch 不应等待本次 run 中不存在的上一 epoch
        ack。后续调用不会覆盖该值，避免每个 epoch 都被误当成首次启动。
        """
        if self._first_epoch is None:
            self._first_epoch = int(epoch)

    def _claim_consumer_epoch(self, epoch: int) -> None:
        """保证同一个 worker reader 的 epoch 严格递增。

        persistent worker 重建 fetcher 时会再次调用数据集 ``__iter__``。若上层没有把 epoch
        传下来，旧实现会退回 epoch 0，并复用已有 ack 让 producer 瞬间越过消费者。这里把
        这种状态回退改成即时、可诊断的异常，而不是数小时后才超时。
        """
        epoch = int(epoch)
        previous = self._last_consumer_epoch
        if previous is not None and epoch != previous + 1:
            raise RollingStateError(
                "rolling consumer epoch must increase exactly once per iterator: "
                f"previous={previous}, requested={epoch}, rank={self.local_rank}"
            )
        self._last_consumer_epoch = epoch
        self.set_first_epoch(epoch)

    @staticmethod
    def _previous_epoch_pool_for_slot(num_pools: int, slot_id: int) -> int | None:
        if num_pools <= 0:
            return None
        candidates = (num_pools - 2, num_pools - 1)
        for pool_id in candidates:
            if pool_id >= 0 and pool_id % ROLLING_POOL_SLOTS == slot_id:
                return pool_id
        return None

    def _mark_consumed(
        self,
        epoch: int,
        pool_id: int,
        num_pools: int,
        worker_id: int,
    ) -> None:
        generation = self._generation(epoch, pool_id, num_pools)
        ack_dir = self._ack_dir(generation)
        ack_dir.mkdir(parents=True, exist_ok=True)
        ack_path = self._ack_path(generation, worker_id=worker_id)
        tmp_path = ack_dir / f".rank-{self.local_rank}.w{worker_id}.tmp"
        payload = {
            "version": _LAYOUT_VERSION,
            "epoch": int(epoch),
            "pool_id": int(pool_id),
            "generation": int(generation),
            "local_rank": int(getattr(self, "local_rank", 0)),
            "local_world_size": int(self.local_world_size),
            "worker_id": int(worker_id),
        }
        try:
            with tmp_path.open("w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2, sort_keys=True)
                file.flush()
                os.fsync(file.fileno())
            os.replace(tmp_path, ack_path)
        except FileNotFoundError:
            # 并发竞态：其他进程已把本进程的 tmp 改名成 ack，或 ack 已由他人写入。
            # 目标是让 ack 就位即可，这里 tmp 已不存在，无需处理。
            tmp_path.unlink(missing_ok=True)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _mark_released(
        self,
        epoch: int,
        pool_id: int,
        num_pools: int,
        worker_id: int,
    ) -> None:
        """记录 worker 放弃尚未读完的 pool。

        ``released`` 与 ``done`` 对 producer 都表示“该 worker 不会再读取此 slot”，但单独
        使用不同文件名保留了诊断信息，也避免把提前停止误认为正常消费完成。
        """
        generation = self._generation(epoch, pool_id, num_pools)
        ack_dir = self._ack_dir(generation)
        ack_dir.mkdir(parents=True, exist_ok=True)
        release_path = self._release_path(generation, worker_id=worker_id)
        tmp_path = ack_dir / f".rank-{self.local_rank}.w{worker_id}.released.tmp"
        payload = {
            "version": _LAYOUT_VERSION,
            "epoch": int(epoch),
            "pool_id": int(pool_id),
            "generation": int(generation),
            "local_rank": int(getattr(self, "local_rank", 0)),
            "local_world_size": int(self.local_world_size),
            "worker_id": int(worker_id),
            "status": "released",
        }
        try:
            with tmp_path.open("w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2, sort_keys=True)
                file.flush()
                os.fsync(file.fileno())
            os.replace(tmp_path, release_path)
        except FileNotFoundError:
            tmp_path.unlink(missing_ok=True)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _wait_consumed(
        self,
        epoch: int,
        pool_id: int,
        num_pools: int,
        num_workers: int = 1,
        stop_event: threading.Event | None = None,
    ) -> bool:
        generation = self._generation(epoch, pool_id, num_pools)
        deadline = time.monotonic() + self.wait_timeout_s
        t0 = time.monotonic()
        last_log = 0.0
        last_state = None
        missing = []
        stop_event = stop_event or self._producer_stop
        # 停滞判据：``missing`` 集合（还有哪些 rank-worker 没 ack）如果长时间**完全不再
        # 变化**，说明消费侧真的停了，而不是「只是慢」。后者在正常训练里很常见——producer
        # 拷完一个 pool 是秒级，而消费者跑完一个 pool 要一个完整训练周期（实测 ≈733s），
        # 因此每写一个 pool 都会等上一整个周期，光靠 wait_timeout_s 无法区分。
        # 集合一旦缩小（有 worker 完成）就重置计时，所以「慢但在前进」不会被误杀。
        stalled_since = t0
        stalled_state = tuple(sorted(missing))
        # 进入打一条；退出（含所有 return 与 raise 出口）由下面的 finally 统一打一条。
        # 卡住时「看不到 done」就等于「还卡在这里」，不必再靠推理。
        # 正常路径只有这两条，不会随 0.05s 轮询刷屏。
        log_info(
            "[producer] wait_consumed start epoch=%d pool_id=%d rank=%d pid=%d num_workers=%d",
            int(epoch),
            int(pool_id),
            int(getattr(self, "local_rank", 0)),
            os.getpid(),
            int(num_workers),
        )
        # 出口统一用一个变量描述，finally 只打一条：这样以后新增任何 raise 都不会漏记
        # （逐个在 raise 前补日志的写法一定会漏）。
        result = "error"
        try:
            while True:
                if self._stop_requested() or stop_event.is_set():
                    result = "stop"
                    return False
                missing = [
                    (rank, worker_id)
                    for rank in range(self.local_world_size)
                    for worker_id in range(int(num_workers))
                    if not self._is_consumed_or_released(generation, rank, worker_id)
                ]
                if not missing:
                    result = "consumed"
                    return True
                now = time.monotonic()
                # ack 集合变化 = 有 worker 完成 = 在前进，重置停滞计时。
                current_state = tuple(sorted(missing))
                if current_state != stalled_state:
                    stalled_state = current_state
                    stalled_since = now
                if now - t0 >= self.stall_warn_after_s:
                    state_key = current_state
                    if state_key != last_state and now - last_log >= self.stall_repeat_s:
                        last_log = now
                        last_state = state_key
                        _print_stall(
                            "wait_consumed",
                            f"epoch={epoch} pool_id={pool_id} generation={generation} "
                            f"num_workers={num_workers} "
                            f"elapsed={now - t0:.0f}s "
                            f"unchanged={now - stalled_since:.0f}s "
                            f"missing_rank_workers={missing}",
                        )
                # 停滞超过 stall_timeout_s 直接判死：不必等满 wait_timeout_s（默认 7200s）。
                # 只有「集合长时间一个都没变」才触发，正常流水（集合持续缩小）不受影响。
                if self.stall_timeout_s > 0 and now - stalled_since >= self.stall_timeout_s:
                    result = "stalled"
                    raise RollingStateError(
                        "Rolling pool consumption ack stopped making progress "
                        f"epoch={epoch} pool_id={pool_id} generation={generation} "
                        f"unchanged={now - stalled_since:.0f}s "
                        f"(stall_timeout_s={self.stall_timeout_s:.0f}); "
                        f"missing_rank_workers={missing}"
                    )
                if now >= deadline:
                    result = "timeout"
                    raise RollingStateError(
                        "Timed out waiting for rolling pool consumption ack "
                        f"epoch={epoch} pool_id={pool_id} generation={generation}; "
                        f"missing_rank_workers={missing}"
                    )
                time.sleep(0.05)
        finally:
            log_info(
                "[producer] wait_consumed done epoch=%d pool_id=%d rank=%d "
                "waited=%.1fs result=%s",
                int(epoch),
                int(pool_id),
                int(getattr(self, "local_rank", 0)),
                time.monotonic() - t0,
                result,
            )


__all__ = ["AckMixin"]
