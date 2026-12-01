"""多 DataLoader worker 分片与 pool 完成事件 / per-worker ack 的纯逻辑测试。

这里不启动真实 DataLoader 或多个 /dev/shm 进程，只锁定分片推导、边界事件和 ack
命名等确定性不变量；端到端死锁由训练冒烟脚本另行验证。
"""

from pathlib import Path
import time

import pytest

from rolling_cache.rolling_cache import (
    PoolFinished,
    RollingDecodedCacheReader,
    RollingStateError,
    _worker_info,
    worker_batch_ids,
)


def _fake_reader(local_rank=0, local_world_size=4, shm_root="/tmp/rck"):
    """返回一个未初始化 /dev/shm 的浅 reader，仅用于测 ack 路径拼接。"""
    reader = object.__new__(RollingDecodedCacheReader)
    reader.local_rank = local_rank
    reader.local_world_size = local_world_size
    reader._shm_root = Path(shm_root)
    reader.stall_warn_after_s = 0.01
    reader.stall_repeat_s = 1.0
    # 停滞判据单独由 test_stall_timeout_* 覆盖；这里只为让 wait_timeout_s 生效。
    reader.stall_timeout_s = 0.0
    reader.wait_timeout_s = 0.5
    import threading
    reader._producer_stop = threading.Event()
    return reader


def test_ack_path_per_worker_naming():
    reader = _fake_reader(local_rank=2)
    path = reader._ack_path(generation=5, rank=2, worker_id=3)
    assert path.name == "rank-2.w3.done"
    assert str(path.parent) == str(Path("/tmp/rck/acks/g5"))


def test_generation_formula():
    reader = _fake_reader()
    assert reader._generation(0, 9, 779) == 9
    assert reader._generation(1, 0, 779) == 779


def test_clear_own_run_dir_keeps_lock_and_root(tmp_path):
    """启动清空只删本次 run 目录内容，保留 .init.lock 与目录本身。"""
    root = tmp_path / "run"
    root.mkdir()
    (root / "slot-0").mkdir()
    (root / "slot-1").mkdir()
    (root / "acks").mkdir()
    (root / "layout.json").write_text("{}")
    (root / ".init.lock").write_text("x")

    reader = _fake_reader(shm_root=str(root))
    reader._clear_own_run_dir()

    # 旧 slot/acks/layout 被清空
    assert not (root / "slot-0").exists()
    assert not (root / "slot-1").exists()
    assert not (root / "acks").exists()
    assert not (root / "layout.json").exists()
    # .init.lock 与 run 目录本身保留
    assert (root / ".init.lock").exists()
    assert root.is_dir()


def test_clear_own_run_dir_is_scoped_to_own_dir(tmp_path):
    """清空只作用于 run 目录，不触碰兄弟目录。"""
    root = tmp_path / "run"
    sibling = tmp_path / "other_schema"
    root.mkdir()
    sibling.mkdir()
    (root / "slot-0").mkdir()
    (sibling / "slot-0").mkdir()
    (sibling / "keep.txt").write_text("keep")

    reader = _fake_reader(shm_root=str(root))
    reader._clear_own_run_dir()

    assert not (root / "slot-0").exists()
    # 兄弟目录内容不受影响
    assert (sibling / "slot-0").exists()
    assert (sibling / "keep.txt").read_text() == "keep"


def test_acked_iterator_marks_pool_on_finished_event():
    """_acked_iterator 只把 batch 里的编码 yield 给下游，遇到 PoolFinished 时写 per-worker
    ack 而非把事件透传，且不再用 finally 伪造未消费 pool 的 ack。"""
    from rolling_cache.rolling_dataset import RollingShardedDataset

    marks = []

    class FakeReader:
        def set_first_epoch(self, epoch):
            pass

        def pool_batch_plan(self, epoch):
            return [2, 2], 2

        def iter_epoch_batches(self, epoch):
            # 模拟 num_workers=2 下某 worker 的分片 + pool 边界事件。
            yield [100, 101]          # pool 0 的 batch
            yield PoolFinished(0)
            yield [102]               # pool 1 的 batch
            yield PoolFinished(1)

        def mark_pool_consumed(self, epoch, pool_id, num_pools, worker_id=0):
            marks.append((epoch, pool_id, num_pools, worker_id))

    ds = object.__new__(RollingShardedDataset)
    ds.roll_reader = FakeReader()

    yielded = list(ds._acked_iterator(0))

    # 下游只拿到编码，不拿到 PoolFinished。
    assert yielded == [100, 101, 102]
    # 每个 pool 完成时写一次 ack；num_pools=2；worker_id 默认 0（主线程 _worker_info()==(0,1)）。
    assert marks == [(0, 0, 2, 0), (0, 1, 2, 0)]


def test_worker_batch_ids_cover_without_overlap():
    """多个 worker 的 batch_id 互斥且并集覆盖 [0, num_batches)。"""
    num_batches = 64
    num_workers = 4
    shards = [worker_batch_ids(num_batches, w, num_workers) for w in range(num_workers)]
    union = sorted(b for shard in shards for b in shard)
    assert union == list(range(num_batches))
    # 互斥：任意两个分片无交集
    for i in range(num_workers):
        for j in range(i + 1, num_workers):
            assert set(shards[i]).isdisjoint(shards[j])


def test_worker_batch_ids_remainder_distribution():
    """num_batches 不被 num_workers 整除时，余数 batch 分给 worker_id 较小者。"""
    num_batches = 10
    num_workers = 4
    shards = [worker_batch_ids(num_batches, w, num_workers) for w in range(num_workers)]
    # 总覆盖无遗漏
    union = sorted(b for shard in shards for b in shard)
    assert union == list(range(num_batches))
    # 前 num_batches % num_workers 个 worker 各多 1 个
    lengths = [len(s) for s in shards]
    assert lengths == [3, 3, 2, 2]


def test_worker_batch_ids_single_worker_identity():
    """单 worker 时等于完整 range。"""
    assert worker_batch_ids(64, 0, 1) == list(range(64))


def test_worker_batch_ids_empty_worker():
    """num_batches < num_workers 时，较大的 worker_id 没有 batch。"""
    assert worker_batch_ids(2, 0, 4) == [0]
    assert worker_batch_ids(2, 1, 4) == [1]
    assert worker_batch_ids(2, 2, 4) == []
    assert worker_batch_ids(2, 3, 4) == []


def test_worker_info_main_thread():
    """主线程不在 DataLoader worker 上下文，返回 (0, 1)。"""
    assert _worker_info() == (0, 1)


def test_pool_finished_carries_pool_id():
    event = PoolFinished(7)
    assert event.pool_id == 7


def test_wait_consumed_logs_waiting_when_no_ack(capsys):
    """消费者 ack 缺失时，_wait_consumed 超过 stall_warn_after_s 打印一次等待日志。

    措辞用 ``waiting`` 而非 ``stall``：producer 每写一个 pool 都要等大约一个消费周期，
    长等待本身是正常流水重叠，标成 "stall" 会误导排查。
    """
    reader = _fake_reader(local_rank=0)
    # 没有写任何 ack 文件 -> 一直 missing -> 触发等待告警，最终超时抛异常。
    with pytest.raises(Exception) as exc:
        reader._wait_consumed(0, 0, 25, num_workers=4)

    assert "ack" in str(exc.value) or "consumption" in str(exc.value)
    out = capsys.readouterr().out
    assert "[rolling][waiting] wait_consumed" in out
    assert "epoch=0 pool_id=0" in out


def test_stall_timeout_fires_when_ack_set_never_changes():
    """ack 集合长时间完全不变 = 真卡死，应在 stall_timeout_s 后立即失败。

    不必等满 wait_timeout_s（默认 7200s），这是「卡住 2 小时才发现」的解决办法。
    """
    reader = _fake_reader(local_rank=0)
    reader.wait_timeout_s = 30.0     # 远大于 stall_timeout_s，验证不是靠它失败
    reader.stall_warn_after_s = 30.0  # 连日志都不打，纯测判据
    reader.stall_timeout_s = 0.2

    started = time.monotonic()
    with pytest.raises(RollingStateError, match="stopped making progress"):
        reader._wait_consumed(0, 0, 25, num_workers=2)
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"停滞判据应在 stall_timeout_s 附近触发，实际 {elapsed:.1f}s"
    assert elapsed < reader.wait_timeout_s


def test_stall_timeout_does_not_fire_while_ack_set_shrinks(tmp_path):
    """「慢但在前进」不能被误杀：ack 集合每缩小一次就重置停滞计时。

    构造：一直没 ack 时停滞判据会在 stall_timeout_s 触发；但若在判据窗口内陆续有
    worker 完成 ack（集合持续缩小），就应继续等，而不是报 "no progress"。
    """
    reader = _fake_reader(local_rank=0, local_world_size=1, shm_root=str(tmp_path))
    reader.wait_timeout_s = 30.0
    reader.stall_warn_after_s = 30.0
    reader.stall_timeout_s = 0.3

    # 一个后台线程每 0.1s 补一个 worker 的 ack，模拟「慢但在前进」。
    num_workers = 5
    stop = False

    def ack_slowly():
        for worker_id in range(num_workers):
            if stop:
                return
            time.sleep(0.1)
            reader.mark_pool_consumed(0, 0, 25, worker_id=worker_id)

    import threading

    thread = threading.Thread(target=ack_slowly, daemon=True)
    thread.start()
    try:
        # 集合持续缩小 -> 全部 ack 后正常返回 True，不会因停滞判据被误杀。
        assert reader._wait_consumed(0, 0, 25, num_workers=num_workers) is True
    finally:
        stop = True
        thread.join(timeout=2.0)


def test_stall_timeout_zero_disables_the_judgement():
    """stall_timeout_s=0 关闭停滞判据，只保留 wait_timeout_s 作为上限。"""
    reader = _fake_reader(local_rank=0)
    reader.stall_timeout_s = 0.0
    reader.wait_timeout_s = 0.5
    reader.stall_warn_after_s = 30.0

    with pytest.raises(RollingStateError, match="Timed out waiting"):
        reader._wait_consumed(0, 0, 25, num_workers=2)


def test_stall_timeout_is_disabled_by_default():
    """默认必须关闭停滞判据。

    阈值的正确量级是「一个 pool 的完整消费周期」：消费者在 pool 的最后一个样本才写
    ack，所以某个 worker 的 ack 在整个 pool 内不会翻转，``unchanged`` 天然 ≈ 733s
    (num_loaders=32/window=64 实测)，且随配置与冷热缓存变化。固定默认值必然在某档
    配置上误杀正常训练，因此默认不开，由使用者按自己测得的周期显式开启。
    """
    import inspect

    parameter = inspect.signature(RollingDecodedCacheReader.__init__).parameters[
        "stall_timeout_s"
    ]
    assert parameter.default is None, "应保持 None，由 __init__ 解释为 0（关闭）"
