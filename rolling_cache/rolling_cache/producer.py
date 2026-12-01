"""RollingDecodedCacheReader 的「producer 写侧」mixin。

负责把磁盘窗口并发拷贝进 /dev/shm slot、生成置换、发布 slot meta，以及 producer
线程的生命周期管理（启动/结束/异常记录）。依赖 ``_wait_consumed``（ack mixin）与
``_open_slot_arrays``（layout mixin）等，通过 mixin 供主类组合。

不 import 主类，避免循环依赖。
"""

from __future__ import annotations

import logging
import os
import threading
import time

from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from rolling_cache._util import _LAYOUT_VERSION, log_info
from rolling_cache.errors import (
    RollingDecodedCacheError,
    RollingStateError,
)
from rolling_cache.geometry import _json_write

log = logging.getLogger(__name__)


class ProducerMixin:
    """producer 写侧相关方法；由 :class:`RollingDecodedCacheReader` 组合。"""

    def _copy_window(self, window: dict, offset: int, destinations: dict[str, np.memmap]) -> None:
        self.disk_reader.copy_range_to(
            window["global_start"], window["global_end"], destinations, offset
        )

    def _load_pool(
        self,
        pool_id: int,
        epoch: int,
        pools: list[list[dict]],
        stop_event: threading.Event | None = None,
    ) -> dict | None:
        # 用 getattr 兜底：本方法跑在 producer 线程里，属性一旦缺失就会在线程内抛
        # AttributeError 把 producer 静默弄死，而主线程还在等它——正好变成「卡住且无
        # 日志」。缺省当作主进程（宁可多试一次，也不要静默死掉）。
        if not getattr(self, "is_main_process", True):
            raise RollingDecodedCacheError("non-main rank attempted to write rolling pool")
        stop_event = stop_event or self._producer_stop
        if self._stop_requested() or stop_event.is_set():
            return None

        slot_id = pool_id % self.pool_slots
        windows = pools[pool_id]
        valid = sum(int(window["length"]) for window in windows)
        generation = self._generation(epoch, pool_id, len(pools))
        num_batches = valid // self.effective_batch_size
        meta = {
            "version": _LAYOUT_VERSION,
            "epoch": int(epoch),
            "pool_id": int(pool_id),
            "slot_id": int(slot_id),
            "generation": int(generation),
            "valid": int(valid),
            "num_batches": int(num_batches),
            "windows": windows,
        }

        slot_dir = self._slot_dir(slot_id)
        slot_dir.mkdir(parents=True, exist_ok=True)
        self._slot_meta_path(slot_id).unlink(missing_ok=True)
        self._perm_path(slot_id).unlink(missing_ok=True)

        destinations = self._open_slot_arrays(slot_id, writable=True)
        offsets = []
        offset = 0
        for window in windows:
            offsets.append((window, offset))
            offset += int(window["length"])

        try:
            with ThreadPoolExecutor(max_workers=min(self.num_loaders, len(windows))) as pool:
                futures = [
                    pool.submit(self._copy_window, window, window_offset, destinations)
                    for window, window_offset in offsets
                ]
                for future in as_completed(futures):
                    future.result()

            permutation = np.random.default_rng(
                self.seed + int(epoch) * 1_000_003 + int(pool_id)
            ).permutation(valid)
            perm_array = np.memmap(
                self._perm_path(slot_id), dtype=np.int64, mode="w+", shape=(valid,)
            )
            perm_array[:] = permutation
            perm_array.flush()
            del perm_array

            for array in destinations.values():
                array.flush()
        finally:
            del destinations

        # 取消发生在复制期间时，丢弃不完整 slot，不发布 meta。调用方会先等待该线程退出，
        # 下一 epoch 再重新完整写入同一个 slot。
        if self._stop_requested() or stop_event.is_set():
            self._slot_meta_path(slot_id).unlink(missing_ok=True)
            self._perm_path(slot_id).unlink(missing_ok=True)
            return None
        if not slot_dir.is_dir():
            raise RollingStateError(
                f"rolling slot directory disappeared before pool publish: {slot_dir}"
            )
        _json_write(self._slot_meta_path(slot_id), meta)
        return meta

    def _run_producer(
        self,
        epoch: int,
        pools: list[list[dict]],
        num_workers: int = 1,
        stop_event: threading.Event | None = None,
    ) -> None:
        num_pools = len(pools)
        num_workers = max(1, int(num_workers))
        max_load_attempts = 3
        # 同样用 getattr 兜底：这行在 producer 线程入口，属性缺失会让线程直接死而主线程
        # 继续等。缺省视为第一轮 epoch（与显式传 None 等价）。
        first_epoch_raw = getattr(self, "_first_epoch", None)
        first_epoch = first_epoch_raw if first_epoch_raw is not None else int(epoch)
        stop_event = stop_event or self._producer_stop
        # 线程启动 / 退出各一条：卡住时「有 started 但无 exiting」= 线程还活着（卡在某处），
        # 「有 exiting」= 线程已退出，卡点在别的地方。这是区分两者的唯一直接证据。
        log_info(
            "[producer] started epoch=%d rank=%d pid=%d thread=%s num_pools=%d num_workers=%d",
            int(epoch),
            int(getattr(self, "local_rank", 0)),
            os.getpid(),
            threading.current_thread().name,
            num_pools,
            num_workers,
        )
        exit_reason = "completed"
        try:
            for pool_id in range(num_pools):
                slot_id = pool_id % self.pool_slots
                if pool_id >= self.pool_slots:
                    if not self._wait_consumed(
                        int(epoch),
                        pool_id - self.pool_slots,
                        num_pools,
                        num_workers,
                        stop_event=stop_event,
                    ):
                        exit_reason = "stopped_by_wait_consumed"
                        return
                elif int(epoch) > first_epoch:
                    previous_num_pools = len(self._plan_epoch(int(epoch) - 1))
                    previous_pool = self._previous_epoch_pool_for_slot(
                        previous_num_pools, slot_id
                    )
                    if previous_pool is not None:
                        if not self._wait_consumed(
                            int(epoch) - 1,
                            previous_pool,
                            previous_num_pools,
                            num_workers,
                            stop_event=stop_event,
                        ):
                            exit_reason = "stopped_by_previous_epoch_wait"
                            return
                if self._stop_requested() or stop_event.is_set():
                    exit_reason = "stopped_before_load"
                    return
                last_error = None
                for attempt in range(max_load_attempts):
                    try:
                        loaded = self._load_pool(
                            pool_id,
                            int(epoch),
                            pools,
                            stop_event=stop_event,
                        )
                        if loaded is None:
                            exit_reason = "stopped_during_load"
                            return
                        break
                    except FileNotFoundError as error:
                        last_error = error
                        log.warning(
                            "rolling pool files disappeared while loading; retrying epoch=%d "
                            "pool_id=%d attempt=%d/%d: %s",
                            int(epoch),
                            pool_id,
                            attempt + 1,
                            max_load_attempts,
                            error,
                        )
                        # 直接 print 到 stdout，确保 loguru-only 环境下可见。
                        print(
                            f"rolling pool files disappeared while loading; "
                            f"retrying epoch={int(epoch)} pool_id={pool_id} "
                            f"attempt={attempt + 1}/{max_load_attempts}: {error}",
                            flush=True,
                        )
                        time.sleep(0.2)
                else:
                    raise last_error
        except BaseException as error:
            exit_reason = f"error:{type(error).__name__}"
            log.exception("rolling producer failed epoch=%d", int(epoch))
            self._producer_error = error
            # 直接 print 到 stdout。这里改用 getattr：本行在 except 分支里，它自己若抛
            # AttributeError 就会把真正的异常吞掉，排障时只见"打印失败"不见根因。
            print(
                f"[rolling] producer failed epoch={int(epoch)} "
                f"rank={getattr(self, 'local_rank', '?')} "
                f"is_main={getattr(self, 'is_main_process', '?')}: {error!r}",
                flush=True,
            )
            return
        finally:
            log_info(
                "[producer] exiting epoch=%d rank=%d pid=%d reason=%s",
                int(epoch),
                int(getattr(self, "local_rank", 0)),
                os.getpid(),
                exit_reason,
            )

    def _start_producer(
        self,
        epoch: int,
        pools: list[list[dict]],
        num_workers: int,
    ) -> tuple[threading.Thread, threading.Event]:
        """启动当前 epoch 的唯一 producer，并拒绝与旧线程并发。"""
        if self._stop_requested():
            raise RollingStateError("rolling reader is closed; cannot start producer")

        previous = self._producer_thread
        if previous is not None and previous.is_alive():
            raise RollingStateError(
                "refusing to start a second rolling producer while the previous one is alive: "
                f"previous_epoch={self._producer_epoch}, requested_epoch={int(epoch)}"
            )
        if self._producer_error is not None:
            raise self._producer_error

        cancel = threading.Event()
        producer_thread = threading.Thread(
            target=self._run_producer,
            args=(int(epoch), pools),
            kwargs={"num_workers": int(num_workers), "stop_event": cancel},
            name=f"rolling-producer-e{int(epoch)}",
            daemon=True,
        )
        self._producer_cancel = cancel
        self._producer_epoch = int(epoch)
        self._producer_thread = producer_thread
        producer_thread.start()
        return producer_thread, cancel

    def _finish_producer(
        self,
        producer_thread: threading.Thread,
        cancel: threading.Event,
        *,
        completed: bool,
    ) -> None:
        """结束 producer 生命周期；未完整消费 epoch 时先取消，再严格等待线程退出。"""
        if not completed and producer_thread.is_alive():
            cancel.set()

        producer_thread.join(timeout=self.wait_timeout_s)
        if producer_thread.is_alive():
            error = RollingStateError(
                "rolling producer did not exit after cancellation; refusing to start another "
                f"producer (epoch={self._producer_epoch}, timeout={self.wait_timeout_s}s)"
            )
            self._producer_error = error
            raise error

        if self._producer_thread is producer_thread:
            self._producer_thread = None
            self._producer_cancel = None
            self._producer_epoch = None


__all__ = ["ProducerMixin"]
