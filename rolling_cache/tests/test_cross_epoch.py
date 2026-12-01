"""跨 epoch、producer 生命周期与真实 DataLoader 的回归测试。"""

from __future__ import annotations

import gc
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from rolling_cache import CompositeRollingDataset, RollingShardedDataset, StepSampleCache
from rolling_cache.rolling_cache import (
    PoolBatch,
    RollingDecodedCacheReader,
    RollingStateError,
)


class _SequenceSource:
    """不含视频的确定性 source，value/global_step 都等于样本序号。"""

    def __init__(self, num_steps: int = 32):
        self._num_steps = int(num_steps)

    @property
    def num_steps(self) -> int:
        return self._num_steps

    def field_specs(self) -> dict[str, dict]:
        return {"value": {"frame_shape": [1], "dtype": "int64"}}

    def decode_step(self, global_step: int) -> dict[str, np.ndarray]:
        return {"value": np.array([global_step], dtype=np.int64)}

    def episode_of(self, global_step: int) -> tuple[int, int]:
        return (0, int(global_step))


class _GlobalStepProcessor:
    def __call__(self, inputs: dict[str, np.ndarray]) -> int:
        return int(inputs["__global_step__"][0])


def _identity_inputs(slot_sample: dict[str, np.ndarray], global_step: int):
    assert int(slot_sample["__global_step__"][0]) == int(global_step)
    return slot_sample


class _DecodedConfig:
    def __init__(self, *, num_loaders: int = 2, window_size: int = 4):
        self.rolling_num_loaders = int(num_loaders)
        self.rolling_window_size = int(window_size)
        self.wait_timeout_s = 5.0


@pytest.fixture(autouse=True)
def _single_process_environment(monkeypatch):
    """真实 DataLoader 测试固定在单 rank，避免继承外部 torchrun 环境。"""
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")


@pytest.fixture(scope="module")
def _built_cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("cross_epoch_disk")
    source = _SequenceSource(32)
    cache = StepSampleCache(
        source,
        dataset_path=root / "dataset",
        source_config={"kind": "cross-epoch-test"},
        root=root / "cache",
        frames_per_shard=16,
        cache_build_workers=1,
        write_concurrency=1,
    )
    cache.build()
    return source, cache


def _make_dataset(
    source: _SequenceSource,
    cache: StepSampleCache,
    shm_root: Path,
    *,
    num_loaders: int = 2,
    window_size: int = 4,
) -> RollingShardedDataset:
    return RollingShardedDataset(
        sample_source=source,
        sample_cache=cache,
        processor=_GlobalStepProcessor(),
        step_to_processor_inputs=_identity_inputs,
        decoded_cache_cfg=_DecodedConfig(
            num_loaders=num_loaders,
            window_size=window_size,
        ),
        batch_size=1,
        seed=42,
        shm_root=shm_root,
    )


def _shutdown_loader(loader: DataLoader) -> None:
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()
    del loader
    gc.collect()


@pytest.mark.parametrize(
    ("num_workers", "persistent_workers"),
    [
        (0, False),
        (2, False),
        (2, True),
        (4, False),
        (4, True),
    ],
)
def test_real_dataloader_three_epochs_no_duplicates_or_rollback(
    tmp_path,
    _built_cache,
    num_workers,
    persistent_workers,
):
    """真实 DataLoader 连续三轮，每轮只消费自己的 epoch 且样本不重不漏。"""
    source, cache = _built_cache
    dataset = _make_dataset(source, cache, tmp_path / "shm")
    kwargs = {
        "batch_size": 4,
        "num_workers": num_workers,
        "persistent_workers": persistent_workers,
        "drop_last": True,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **kwargs)

    try:
        assert len(dataset) == 32
        assert len(loader) == 8
        for epoch in range(3):
            dataset.set_epoch(epoch)
            values = [int(value) for batch in loader for value in batch.tolist()]
            assert len(values) == 32
            assert sorted(values) == list(range(32))

            num_pools = dataset.roll_reader.pool_batch_plan(epoch)[1]
            logical_workers = max(1, num_workers)
            for pool_id in range(num_pools):
                generation = dataset.roll_reader._generation(epoch, pool_id, num_pools)
                for worker_id in range(logical_workers):
                    assert dataset.roll_reader._ack_path(
                        generation,
                        rank=0,
                        worker_id=worker_id,
                    ).is_file()
    finally:
        _shutdown_loader(loader)


def test_persistent_workers_release_interrupted_epoch_then_continue(tmp_path, _built_cache):
    """中途 reset persistent worker 时写 released，下一 epoch 仍能完整运行。"""
    source, cache = _built_cache
    dataset = _make_dataset(source, cache, tmp_path / "shm")
    loader = DataLoader(
        dataset,
        batch_size=4,
        num_workers=2,
        persistent_workers=True,
        prefetch_factor=1,
        drop_last=True,
    )

    try:
        dataset.set_epoch(0)
        interrupted = iter(loader)
        first_batch = next(interrupted)
        assert len(first_batch) == 4

        # 对同一个 persistent DataLoader 再次 iter() 会销毁旧 fetcher 并重建。旧数据集
        # 生成器必须释放未消费 pool，不能留下 producer 永久等待的 ack。
        dataset.set_epoch(1)
        resumed = iter(loader)
        values = [int(value) for batch in resumed for value in batch.tolist()]
        assert sorted(values) == list(range(32))

        released = list(dataset.roll_reader.cache_dir.glob("acks/g*/rank-0.w*.released"))
        assert released, "interrupted epoch should leave diagnostic released markers"

        num_pools = dataset.roll_reader.pool_batch_plan(1)[1]
        for pool_id in range(num_pools):
            generation = dataset.roll_reader._generation(1, pool_id, num_pools)
            for worker_id in range(2):
                assert dataset.roll_reader._ack_path(
                    generation,
                    rank=0,
                    worker_id=worker_id,
                ).is_file()
    finally:
        _shutdown_loader(loader)


def test_empty_worker_shards_ack_every_pool(tmp_path, _built_cache):
    """每个 pool 仅 2 个 batch、4 workers 时，空 worker 也必须写 done。"""
    source, cache = _built_cache
    dataset = _make_dataset(
        source,
        cache,
        tmp_path / "shm",
        num_loaders=1,
        window_size=2,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=4,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=True,
    )

    try:
        dataset.set_epoch(0)
        values = [int(value) for batch in loader for value in batch.tolist()]
        assert sorted(values) == list(range(32))

        num_pools = dataset.roll_reader.pool_batch_plan(0)[1]
        for pool_id in range(num_pools):
            generation = dataset.roll_reader._generation(0, pool_id, num_pools)
            for worker_id in range(4):
                assert dataset.roll_reader._ack_path(
                    generation,
                    rank=0,
                    worker_id=worker_id,
                ).is_file()
    finally:
        _shutdown_loader(loader)


class _DatasetReaderStub:
    def __init__(self, batches):
        self.batches = list(batches)
        self.marked = []
        self.released = []
        self.closed = False

    def pool_batch_plan(self, epoch):
        return [2, 1], 2

    def _claim_consumer_epoch(self, epoch):
        pass

    def iter_epoch_batches(self, epoch):
        try:
            yield from self.batches
        finally:
            self.closed = True

    def get_item(self, encoded):
        return {
            "__global_step__": np.array([encoded], dtype=np.int64),
            "value": np.array([encoded], dtype=np.int64),
        }

    def mark_pool_consumed(self, epoch, pool_id, num_pools, worker_id):
        self.marked.append((epoch, pool_id, num_pools, worker_id))

    def release_unconsumed_pools(
        self,
        epoch,
        num_pools,
        completed_pool_ids,
        worker_id,
    ):
        self.released.append((epoch, num_pools, set(completed_pool_ids), worker_id))


def _dataset_with_reader(reader: _DatasetReaderStub) -> RollingShardedDataset:
    dataset = object.__new__(RollingShardedDataset)
    dataset.roll_reader = reader
    dataset.processor = lambda inputs: int(inputs["__global_step__"][0])
    dataset.step_to_processor_inputs = _identity_inputs
    dataset.batch_size = 1
    dataset._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
    dataset._next_local_epoch = None
    return dataset


def test_last_pool_ack_is_written_before_last_sample_is_yielded():
    """调用方拿到最后一个样本后不再 next()，done 也已经写入。"""
    reader = _DatasetReaderStub(
        [
            PoolBatch(0, [10], is_last=True),
            PoolBatch(1, [11], is_last=True),
        ]
    )
    dataset = _dataset_with_reader(reader)
    iterator = iter(dataset)

    assert next(iterator) == 10
    assert reader.marked == [(0, 0, 2, 0)]
    assert next(iterator) == 11
    # 此处没有再调用 next(iterator) 触发 StopIteration，但尾 pool 已确认。
    assert reader.marked == [(0, 0, 2, 0), (0, 1, 2, 0)]

    iterator.close()
    assert reader.closed
    assert reader.released == []


def test_early_close_releases_without_forging_done():
    reader = _DatasetReaderStub(
        [
            PoolBatch(0, [10, 11], is_last=True),
            PoolBatch(1, [12], is_last=True),
        ]
    )
    dataset = _dataset_with_reader(reader)
    iterator = iter(dataset)

    assert next(iterator) == 10
    iterator.close()

    assert reader.closed
    assert reader.marked == []
    assert reader.released == [(0, 2, set(), 0)]


def test_release_marker_is_distinct_from_done(tmp_path):
    reader = object.__new__(RollingDecodedCacheReader)
    reader.local_rank = 0
    reader.local_world_size = 1
    reader._generation_stride = 2
    reader._shm_root = tmp_path

    reader.release_unconsumed_pools(3, 2, {0}, worker_id=1)

    generation = reader._generation(3, 1, 2)
    release_path = reader._release_path(generation, rank=0, worker_id=1)
    assert release_path.is_file()
    assert not reader._ack_path(generation, rank=0, worker_id=1).exists()
    assert json.loads(release_path.read_text())["status"] == "released"


def _producer_lifecycle_reader(tmp_path: Path) -> RollingDecodedCacheReader:
    """构造属性齐全的 reader，专门用于 producer 生命周期测试。

    必须走真实 ``__init__``。历史上这里用 ``object.__new__`` 手工赋值，只覆盖了
    ``__init__`` 设的 27 个字段里的 6 个，结果 ``_run_producer`` 每用到新字段就
    ``AttributeError`` 一次（``_first_epoch`` → ``is_main_process`` →
    ``effective_batch_size`` → …），补一个冒一个。

    ``producer.py`` 对线程入口处用到的字段另有 ``getattr`` 兜底——那保证的是线上不会
    因为缺字段静默卡死；这里保证的是测试贴近真实对象。两件事都要做。
    """
    source = _SequenceSource(8)
    cache = StepSampleCache(
        source,
        dataset_path=tmp_path / "dataset",
        source_config={"kind": "producer-lifecycle-test"},
        root=tmp_path / "cache",
        frames_per_shard=8,
        cache_build_workers=1,
        write_concurrency=1,
    )
    cache.build()
    return RollingDecodedCacheReader(
        cache.build(),
        batch_size=1,
        num_loaders=1,
        # window_size 必须严格大于 per-rank batch_size（几何校验要求）。
        window_size=2,
        shm_root=tmp_path / "shm",
        wait_timeout_s=1.0,
        world_size=1,
        rank=0,
        local_world_size=1,
        local_rank=0,
        is_main_process=True,
    )


def test_producer_cancel_joins_and_refuses_overlap(tmp_path):
    reader = _producer_lifecycle_reader(tmp_path)
    entered = threading.Event()

    def blocking_producer(epoch, pools, num_workers=1, stop_event=None):
        entered.set()
        assert stop_event is not None
        stop_event.wait(1.0)

    reader._run_producer = blocking_producer
    thread, cancel = reader._start_producer(0, [[]], 1)
    assert entered.wait(1.0)

    with pytest.raises(RollingStateError, match="second rolling producer"):
        reader._start_producer(1, [[]], 1)

    reader._finish_producer(thread, cancel, completed=False)
    assert cancel.is_set()
    assert not thread.is_alive()
    assert reader._producer_thread is None


def test_iter_epoch_does_not_clear_previous_producer_error(tmp_path):
    reader = _producer_lifecycle_reader(tmp_path)
    expected = RuntimeError("producer boom")
    reader._producer_error = expected
    reader._initialize = lambda: None
    reader._plan_epoch = lambda epoch: [[{"length": 1}]]
    reader.is_main_process = True
    reader.local_rank = 0

    iterator = reader.iter_epoch_batches(1)
    with pytest.raises(RuntimeError, match="producer boom") as raised:
        next(iterator)
    assert raised.value is expected


def test_generation_uses_fixed_stride_and_epoch_cannot_rollback():
    reader = object.__new__(RollingDecodedCacheReader)
    reader._generation_stride = 25
    reader._last_consumer_epoch = None
    reader._first_epoch = None
    reader.local_rank = 0

    assert reader._generation(0, 24, num_pools=999) == 24
    assert reader._generation(1, 0, num_pools=1) == 25
    assert reader._generation(3, 24, num_pools=2) == 99
    with pytest.raises(RollingStateError, match="out of range"):
        reader._generation(1, 25, num_pools=999)

    # 断点续训可从非 0 epoch 首次进入，之后必须严格 +1。
    reader._claim_consumer_epoch(7)
    reader._claim_consumer_epoch(8)
    with pytest.raises(RollingStateError, match="increase exactly once"):
        reader._claim_consumer_epoch(8)


def test_dataset_len_is_current_rank_sample_count():
    dataset = object.__new__(RollingShardedDataset)
    dataset.batch_size = 3
    dataset._shared_epoch = torch.tensor(4, dtype=torch.int64)

    class Reader:
        def num_epoch_batches(self, epoch):
            assert epoch == 4
            return 7

    dataset.roll_reader = Reader()
    dataset.sample_source = type("Source", (), {"num_steps": 999})()
    assert len(dataset) == 21


def _stop_flag_reader(tmp_path: Path) -> RollingDecodedCacheReader:
    reader = object.__new__(RollingDecodedCacheReader)
    reader.wait_timeout_s = 1.0
    reader._shm_root = tmp_path
    reader.pool_slots = 2
    reader.stall_warn_after_s = 0.01
    reader.stall_repeat_s = 1.0
    reader.stall_timeout_s = 0.0
    reader._producer_stop = threading.Event()
    reader._producer_thread = None
    reader._producer_cancel = None
    reader._producer_epoch = None
    reader._producer_error = None
    reader._run_lock_file = None
    reader._slot_lock_files = {}
    reader._init_lock_file = None
    reader._slot_arrays = {}
    reader._initialized = False
    return reader


def test_close_writes_cross_process_stop_flag(tmp_path):
    """close() 必须落跨进程停止文件。

    producer 线程在 DataLoader worker 子进程里，主进程只设 ``threading.Event``
    到不了子进程；停止标记文件是唯一的跨进程载体。
    """
    reader = _stop_flag_reader(tmp_path)

    assert not reader._stop_requested()

    reader.close()

    assert reader._stop_requested()
    assert reader._stop_flag_path().is_file()


def test_stop_flag_makes_producer_side_wait_bail_out(tmp_path):
    """子进程侧（看不到主进程 Event）也能通过停止文件立刻放弃等待。"""
    reader = _stop_flag_reader(tmp_path)
    # 子进程副本：Event 是独立的、未置位的副本
    reader._producer_stop = threading.Event()
    reader._stop_flag_path().write_text("closed\n", encoding="utf-8")

    started = time.monotonic()
    assert reader._wait_consumed(0, 0, 1, num_workers=2) is False
    # 走停止分支应当立即返回，而不是等满 wait_timeout_s
    assert time.monotonic() - started < 0.5


def test_wait_ready_fails_fast_when_reader_closed(tmp_path):
    """消费者等待已关闭 reader 的 pool 时应立即失败，而不是空等 wait_timeout_s。"""
    reader = _stop_flag_reader(tmp_path)
    reader.local_rank = 0
    reader._generation_stride = 4
    reader._producer_stop.set()

    started = time.monotonic()
    with pytest.raises(RollingStateError, match="closed while waiting"):
        reader._wait_for_ready(0, 0, 4)
    assert time.monotonic() - started < 0.5


def test_stop_flag_is_cleared_at_startup(tmp_path):
    """上一轮 run 留下的停止标记必须在本次启动清理掉，否则新 run 一启动就自杀。"""
    shm_root = tmp_path / "run"
    shm_root.mkdir()
    (shm_root / ".producer_stop").write_text("closed\n", encoding="utf-8")
    (shm_root / ".init.lock").write_text("", encoding="utf-8")

    reader = _stop_flag_reader(shm_root)
    reader._clear_own_run_dir()

    assert not (shm_root / ".producer_stop").exists()


def test_composite_dataset_close_closes_every_child():
    """复合数据集的 close() 要覆盖所有子集，且单个失败不阻断其余子集。"""

    class Child:
        def __init__(self, name, boom=False):
            self.name = name
            self.boom = boom
            self.closed = False

        def close(self):
            if self.boom:
                raise RuntimeError(f"{self.name} boom")
            self.closed = True

    ok1, bad, ok2 = Child("a"), Child("b", boom=True), Child("c")
    composite = object.__new__(CompositeRollingDataset)
    composite._datasets = [ok1, bad, ok2]

    with pytest.raises(RuntimeError, match="boom"):
        composite.close()

    # 失败只汇总上报，不影响其它子集被关闭
    assert ok1.closed and ok2.closed


def test_producer_lifecycle_logs_start_and_exit(tmp_path, capsys):
    """producer 必须打 started / exiting 两条日志，并带 exit reason。

    排查线上「训练跑完不退出」时，「有 started 没 exiting」= 线程还活着（卡在某处），
    有 exiting = 线程已退出、卡点在别处。没有这两条日志就只能靠推理。
    """
    reader = _producer_lifecycle_reader(tmp_path)
    # 空 pools：循环不进入，直接走 completed 路径。
    reader._run_producer(3, [], num_workers=1)
    text = capsys.readouterr().out
    assert "[producer] started epoch=3" in text, text
    assert "[producer] exiting epoch=3" in text, text
    assert "reason=completed" in text, text


def test_producer_exit_reason_records_stop(tmp_path, capsys):
    """被停止时 exit reason 要反映「因停止而退出」，不能笼统写 completed。"""
    reader = _producer_lifecycle_reader(tmp_path)
    # 不能预先置停止标记：_run_producer 在写 pool 之前就会检查它，那样走的是
    # ``stopped_before_load`` 而不是等待分支。这里只让"等 ack"这一步返回 False，
    # 模拟等待途中被停止。
    reader._wait_consumed = lambda *a, **k: False
    # 不写真实 slot（本测试不关心数据，只关心 exit reason）：前两个 pool 假装写完，
    # 第三个 pool 进入等待分支并被"停止"。
    reader._load_pool = lambda *a, **k: {}

    reader._run_producer(0, [[{"length": 1}]] * 3, num_workers=1)
    text = capsys.readouterr().out
    assert "reason=stopped_by_wait_consumed" in text, text


def test_wait_consumed_logs_start_and_done_for_every_exit(tmp_path, capsys):
    """等待的每个出口都要落一条 done，否则「线程已退」和「还卡着」看起来一样。

    尤其是超时抛错：没有 done 的话，日志上「有 start 无 done」既可能是真卡住（线程活着），
    也可能是超时退出（线程已走），而这两种正是最需要区分的。
    """
    reader = _stop_flag_reader(tmp_path)
    reader.stall_warn_after_s = 100.0  # 本测试不关心告警，只看 start/done
    reader.wait_timeout_s = 0.3
    reader.local_world_size = 1

    with pytest.raises(RollingStateError, match="Timed out waiting"):
        reader._wait_consumed(0, 0, 1, num_workers=2)

    text = capsys.readouterr().out
    assert "wait_consumed start epoch=0 pool_id=0" in text, text
    assert "result=timeout" in text, text


def test_wait_consumed_logs_result_stop(tmp_path, capsys):
    """收到停止信号时的 done 要标 result=stop，与超时区分开。"""
    reader = _stop_flag_reader(tmp_path)
    reader._producer_stop.set()

    assert reader._wait_consumed(0, 0, 1, num_workers=2) is False
    text = capsys.readouterr().out
    assert "result=stop" in text, text
