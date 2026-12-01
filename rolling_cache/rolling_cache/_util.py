"""rolling_cache 的纯工具函数与常量（无项目内依赖的叶子模块）。

供 ``layout`` / ``ack`` / ``producer`` / ``rolling_cache`` 共同引用，避免循环 import。
这些符号通过 ``rolling_cache.rolling_cache`` 再导出，保持旧 import 路径不变。
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

_LAYOUT_VERSION = 2
_DEFAULT_SHM_MOUNT = Path("/dev/shm")


def _safe_key(key: str) -> str:
    return key.replace("/", "_")


def _encode_pool_index(slot_id: int, pool_local_idx: int, pool_capacity: int) -> int:
    return int(slot_id) * int(pool_capacity) + int(pool_local_idx)


def _decode_pool_index(idx: int, pool_capacity: int) -> tuple[int, int]:
    return divmod(int(idx), int(pool_capacity))


def worker_batch_ids(num_batches: int, worker_id: int, num_workers: int) -> list[int]:
    """返回某个 DataLoader worker 在 ``num_batches`` 个 batch 中应消费的 ``batch_id`` 列表。

    采用 stride 分片（``batch_id ≡ worker_id (mod num_workers)``），保证同一 rank 的多个
    worker 互不重叠、并集覆盖 ``[0, num_batches)``。``num_batches`` 不必被 ``num_workers``
    整除：余数 batch 会分给 ``worker_id`` 较小的 worker（每个至多多 1 个）。
    """
    num_batches = int(num_batches)
    worker_id = int(worker_id)
    num_workers = max(1, int(num_workers))
    return list(range(worker_id, num_batches, num_workers))


def log_info(msg: str, *args) -> None:
    """低频诊断日志：同时写 std logger 与 stdout，保证 loguru-only 环境下可见。

    训练环境里日志由 loguru 主控，**没有** ``logging.basicConfig``，stdlib logger 的
    ``INFO`` 没有 handler，会落到 ``logging.lastResort``——而它只处理 ``WARNING`` 及以上。
    实测（2026-10-31，300 步中途停止的任务）：走 ``log.info`` 的 ``[producer]`` 系列线上
    一条都看不到，而走 ``log.warning`` + ``print`` 的 ``[rolling][waiting]`` 可见。

    因此诊断日志沿用同一套双写策略。它只用于**低频**节点（线程启动/退出、等待进入/退出），
    不要放进轮询循环——那种地方用 ``_print_stall`` 的节流逻辑。
    """
    text = msg % args if args else msg
    log.info(text)
    print(text, flush=True)


def _print_stall(where: str, context: str) -> None:
    """打印一次「长时间等待中」诊断日志（低频、带统一前缀）。

    只在等待超过阈值后由 :meth:`_wait_consumed` / :meth:`_wait_for_ready` 调用，且已被
    调用方节流（首次 + 状态变化才打），因此不会刷屏。同时写 std logger 与 stdout，
    保证 loguru-only 环境下也可见。

    措辞刻意用 "waiting" 而不是 "stall"：producer 在 ``pool_slots=2`` 下每写一个 pool
    都要等大约一个消费周期（实测 ≈733s/13 pool 配置），这是**正常的流水重叠**，不是
    故障。此前把它标成 ``[rolling][stall]`` 曾让排查者误判为卡死。
    ``elapsed`` 的含义是「已等待时长」，不代表已经卡住了多久。
    """
    msg = f"[rolling][waiting] {where} {context} (elapsed=已等待时长, pipeline 可能正常)"
    log.warning("%s", msg)
    print(msg, flush=True)
