"""通用的滚动解码缓存数据集（IterableDataset），单机多卡。

这是解码缓存子系统面向训练的接入层。它是**数据集无关**的：消费一个
:class:`SampleSource` + 一个 :class:`StepSampleCache` + 一个
:class:`RollingDecodedCacheReader`，只依赖一个小巧的 ``step_to_processor_inputs``
钩子，把一个 slot 样本转成处理器期望的输入消息。

这里遵守 ack 协议：一个 worker 只有在当前 pool 的最后一个样本已经从 slot 复制并完成
processor 处理后才写 ``done``；迭代器提前关闭时写语义不同的 ``released``，表示该 worker
不会再读取这些 slot，而不是伪造“已完整消费”。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import IterableDataset

from rolling_cache.geometry import DecodedCacheValidationError
from rolling_cache.rolling_cache import (
    PoolBatch,
    PoolFinished,
    RollingDecodedCacheReader,
    _worker_info,
    resolve_rolling_process_info,
)
from rolling_cache.sample_source import SampleSource, StepSampleCache


class _PoolSample(int):
    """带 pool 完成元数据的编码索引（保持与 ``int`` 兼容）。"""

    def __new__(cls, value: int, pool_id: int, *, is_last: bool):
        obj = int.__new__(cls, int(value))
        obj.pool_id = int(pool_id)
        obj.is_last = bool(is_last)
        return obj


class RollingShardedDataset(IterableDataset):
    """通过 /dev/shm 的 slot 流式消费一个解码逐步样本缓存的 IterableDataset。

    参数：
        sample_source: 产生自包含样本的 :class:`SampleSource`。
        sample_cache: 基于该 source 的 :class:`StepSampleCache`（磁盘缓存）。
        processor: 项目自己的处理器；接收 ``step_to_processor_inputs`` 的输出。
        step_to_processor_inputs: 把 ``(slot_sample: dict[str, np.ndarray],
            global_step: int)`` 映射为 ``processor`` 可接受的 ``(messages, ...)``。
        decoded_cache_cfg: 滚动几何用的 ``DecodedCacheConfig``。
        batch_size: 每 rank 的 batch 大小。
    """

    # rolling reader 已在 local_rank 维完成跨 rank 分片；accelerate 不应再套
    # IterableDatasetShard。OpenDM Trainer 用此标记选择“每 rank 独立准备”的路径。
    is_rank_sharded = True

    def __init__(
        self,
        sample_source: SampleSource,
        sample_cache: StepSampleCache,
        processor,
        *,
        step_to_processor_inputs: Callable[[dict[str, np.ndarray], int], Any],
        decoded_cache_cfg,
        batch_size: int,
        seed: int = 42,
        shm_root: str | Path | None = None,
        namespace: str | None = None,
    ):
        self.sample_source = sample_source
        self.sample_cache = sample_cache
        self.processor = processor
        self.step_to_processor_inputs = step_to_processor_inputs
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        # ``set_epoch`` 在 DataLoader 主进程调用，而 persistent worker 持有 fork/spawn 后的
        # dataset 副本。共享 CPU tensor 能让 worker 每次重建 fetcher 时读到最新 epoch，
        # 避免旧实现每次 __iter__ 都退回 0。
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self._next_local_epoch: int | None = None

        # 磁盘解码缓存只由 rank-0 构建；其余 rank 等 READY 出现后加载。
        # 避免多 rank 并发构建同一缓存目录导致 build_state.json 竞态。
        # （rank-0 在缓存已存在时 build() 也会快速直接返回复用。）
        process_info = resolve_rolling_process_info()
        is_rank0 = process_info["rank"] == 0
        if is_rank0:
            self.disk_reader = sample_cache.build()
        else:
            self.disk_reader = self._load_after_ready(sample_cache, decoded_cache_cfg)

        self.roll_reader = RollingDecodedCacheReader(
            self.disk_reader,
            batch_size=self.batch_size,
            seed=self.seed,
            shm_root=Path(shm_root) if shm_root is not None else None,
            num_loaders=decoded_cache_cfg.rolling_num_loaders,
            window_size=decoded_cache_cfg.rolling_window_size,
            wait_timeout_s=decoded_cache_cfg.wait_timeout_s,
            namespace=namespace,
        )
        # 必须在 DataLoader worker 启动前由每个 rank 的主进程打开布局。旧实现让 worker0
        # 清理、其他 worker 仅等待 layout 文件；non-persistent workers 的下一 epoch 会让
        # 非 owner 抢先打开上一 epoch 的旧 inode，随后被 worker0 unlink，造成样本错乱。
        self.roll_reader.initialize()

    @classmethod
    def _load_after_ready(cls, sample_cache: StepSampleCache, decoded_cache_cfg):
        """非 rank-0：等待 READY 后加载，并容忍 rank-0 撤销 READY 的瞬时窗口。

        rank-0 在确实需要重建组合缓存时会先撤销 READY（避免其它 rank 读到重建中的
        组合），因此「轮询到 READY」与 ``load()`` 之间仍可能被撤销。这里在同一个超时
        预算内重新等待并重试，避免把这种瞬时窗口当成缓存损坏直接崩溃。

        注意超时来源：这里等的是 **rank-0 建磁盘缓存**，量级是"解码整个数据集"
        （分钟到小时），与生产者/消费者的秒级 ack 同步超时不是一回事，因此用独立的
        ``cache_ready_timeout_s``，不会被 ``wait_timeout_s`` 调小而误伤。
        """
        import time

        timeout = float(getattr(decoded_cache_cfg, "cache_ready_timeout_s", 7200.0))
        deadline = time.monotonic() + timeout
        while True:
            cls._wait_for_cache_ready(sample_cache, decoded_cache_cfg, deadline=deadline)
            try:
                return sample_cache.load()
            except DecodedCacheValidationError as exc:
                if "missing READY" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(2.0)

    @staticmethod
    def _wait_for_cache_ready(
        sample_cache: StepSampleCache, decoded_cache_cfg, *, deadline: float | None = None
    ) -> None:
        """非 rank-0 进程等待 rank-0 构建完成（READY 出现）。

        轮询 ``sample_cache.is_ready()``，直到 READY 标记出现或超时
        （``cache_ready_timeout_s``，默认 7200s）。构建多卡时能避免所有 rank
        同时构建同一缓存目录导致的竞态。
        """
        import time

        timeout = float(getattr(decoded_cache_cfg, "cache_ready_timeout_s", 7200.0))
        if deadline is None:
            deadline = time.monotonic() + timeout
        while not sample_cache.is_ready():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out after {timeout}s waiting for decoded-cache READY "
                    f"at {sample_cache.cache_dir}"
                )
            time.sleep(2.0)

    # -- 迭代 ------------------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        """设置下一次 ``__iter__`` 要消费的 epoch，并同步给 persistent workers。"""
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError(f"epoch must be non-negative, got {epoch}")
        self._shared_epoch.fill_(epoch)

    def _current_epoch(self) -> int:
        shared = getattr(self, "_shared_epoch", None)
        return int(shared.item()) if shared is not None else 0

    def _acked_iterator(self, epoch: int):
        """把 reader 的 pool 事件转换为编码索引流（保留给旧接入方的内部 API）。

        真正的 ack 在 ``__iter__`` 完成 ``get_item`` 和 processor 后执行；这个 helper 不会
        在看到普通 batch 时提前确认，避免 slot 被过早覆写。旧版 fake reader 产出的普通 list
        仍被原样支持，便于下游测试和渐进迁移。
        """
        reader = self.roll_reader
        _, num_pools = reader.pool_batch_plan(int(epoch))
        worker_id, _ = _worker_info()
        for item in reader.iter_epoch_batches(int(epoch)):
            if isinstance(item, PoolFinished):
                reader.mark_pool_consumed(int(epoch), item.pool_id, num_pools, worker_id)
                continue
            if isinstance(item, PoolBatch):
                for sample_index, enc in enumerate(item):
                    yield _PoolSample(
                        enc,
                        item.pool_id,
                        is_last=item.is_last and sample_index == len(item) - 1,
                    )
                continue
            # 兼容旧的 reader：普通 list 没有 pool 元数据，只能作为裸索引透传。
            for enc in item:
                yield enc

    def __iter__(self):
        reader = self.roll_reader
        requested_epoch = self._current_epoch()
        next_local_epoch = getattr(self, "_next_local_epoch", None)
        if next_local_epoch is None:
            epoch = requested_epoch
        else:
            # DataLoader 本身不会调用 IterableDataset.set_epoch；直接使用本地递增保证
            # persistent worker 的第二次 fetcher 从 epoch 1 开始。若上层（如 accelerate）
            # 显式 set_epoch，则允许它跳到更大的 epoch，但绝不回退。
            epoch = max(requested_epoch, next_local_epoch)
        self._next_local_epoch = epoch + 1
        _, num_pools = reader.pool_batch_plan(epoch)
        worker_id, _ = _worker_info()
        completed_pool_ids: set[int] = set()
        reader_iter = None

        try:
            if hasattr(reader, "_claim_consumer_epoch"):
                reader._claim_consumer_epoch(epoch)
            # 一次 DataLoader 迭代只消费一个 rolling epoch。禁止在 worker 预取阶段悄悄
            # 跨到下一 epoch；下一次迭代的 epoch 由 set_epoch 显式推进。
            reader_iter = reader.iter_epoch_batches(epoch)
            for item in reader_iter:
                if isinstance(item, PoolFinished):
                    # 空分片 worker 没有样本需要复制，ready 后即可确认该 pool。
                    reader.mark_pool_consumed(epoch, item.pool_id, num_pools, worker_id)
                    completed_pool_ids.add(item.pool_id)
                    continue
                if not isinstance(item, PoolBatch):
                    raise TypeError(f"unexpected rolling batch type: {type(item)!r}")

                for sample_index, enc in enumerate(item):
                    slot_sample = reader.get_item(enc)
                    global_step = int(slot_sample["__global_step__"][0])
                    inputs = self.step_to_processor_inputs(slot_sample, global_step)
                    output = self.processor(inputs)

                    is_pool_last_sample = item.is_last and sample_index == len(item) - 1
                    if is_pool_last_sample:
                        # get_item 已把 slot 数据复制到私有 ndarray，processor 也已完成；此时
                        # 覆写 slot 不会影响即将交给 DataLoader 的 output。因此在 yield 前 ack，
                        # 不依赖调用方再请求一次 next() 才触发最后一个 pool 的完成事件。
                        reader.mark_pool_consumed(epoch, item.pool_id, num_pools, worker_id)
                        completed_pool_ids.add(item.pool_id)
                    yield output
        finally:
            if reader_iter is not None:
                reader_iter.close()
            if len(completed_pool_ids) < num_pools:
                # drop_last、训练提前停止或 persistent worker reset 都可能关闭生成器。未完成
                # pool 写 released（不会再读），绝不伪造成 done；producer 可据此安全复用 slot。
                reader.release_unconsumed_pools(
                    epoch,
                    num_pools,
                    completed_pool_ids,
                    worker_id,
                )

    def get_dataset_statistics(self):
        """返回数据集的统计信息（供保存到 dataset_statistics.json）。

        直接委托给底层 ``sample_source``，与 ``processor.set_statistics`` 用
        的统计来源一致；若 source 未实现则返回空 dict。
        """
        get_stats = getattr(self.sample_source, "get_dataset_statistics", None)
        return get_stats() if get_stats is not None else {}

    def close(self) -> None:
        """关闭底层 rolling reader，停掉 producer。

        训练结束时调用。它本身是幂等的：重复调用只会在已关闭的 reader 上再走一遍
        无害的清理。收尾报错不应让训练主流程失败，因此异常由调用方（训练收尾钩子）
        决定如何记录，这里只负责传递。
        """
        self.roll_reader.close()

    def __len__(self) -> int:
        """返回当前 rank 在一个 rolling epoch 中实际产出的样本数。

        ``num_epoch_batches`` 的一个 batch 覆盖所有 local rank；本 rank 从中取得
        ``batch_size`` 个样本。不能返回全局 ``sample_source.num_steps``，否则上层会把一个
        DataLoader epoch 拉长 ``local_world_size`` 倍并诱发跨 epoch 预取。
        """
        epoch = self._current_epoch()
        return int(self.roll_reader.num_epoch_batches(epoch) * self.batch_size)


class CompositeSample:
    """复合数据集产出的一帧样本：携带数据集身份，并委托底层 payload 的 dict 协议。

    ``payload`` 是底层 ``RollingShardedDataset`` 的 processor 输出（通常是 dict）。
    本类把 ``dataset_id`` 作为独立属性，同时把 ``__getitem__`` / ``keys`` /
    ``get`` / ``__contains__`` 等 dict 协议委托给 ``payload``，使现有 collator
    （期望 dict）可以透明消费，无需感知包装。
    """

    __slots__ = ("dataset_id", "payload")

    def __init__(self, dataset_id, payload):
        self.dataset_id = dataset_id
        self.payload = payload

    def __getitem__(self, key):
        return self.payload[key]

    def __contains__(self, key):
        return key in self.payload

    def get(self, key, default=None):
        return self.payload.get(key, default)

    def keys(self):
        return self.payload.keys()

    def __iter__(self):
        return iter(self.payload)

    def __repr__(self) -> str:  # pragma: no cover
        return f"CompositeSample(dataset_id={self.dataset_id!r})"


class CompositeRollingDataset(IterableDataset):
    """多数据集「串联」复合消费层（第一版）。

    在一个 rolling epoch 内按 ``seed + epoch`` 的确定性置换决定子数据集顺序，
    逐个完整消费；每个子数据集内部保持其原有的 rank/worker 分片与 ack 协议。
    每个 yield 的样本包装为 :class:`CompositeSample`（含 ``dataset_id``）。

    子数据集必须都是 :class:`RollingShardedDataset`（或暴露相同的最小接口：
    ``set_epoch`` / ``__iter__`` / ``__len__``）。
    """

    # 已在每个子 dataset 内完成 rank 分片；复合层不额外分片。
    is_rank_sharded = True

    def __init__(self, datasets: list, *, seed: int = 42):
        if not datasets:
            raise ValueError("CompositeRollingDataset requires at least one dataset")
        self._datasets = list(datasets)
        self._seed = int(seed)
        self._validate_admission()
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self._next_local_epoch: int | None = None

    def _validate_admission(self) -> None:
        """准入校验：子数据集的关键 schema 必须一致，否则尽早失败。

        第一版串联共用一个 processor 与 collator，因此要求所有子数据集的**全部
        字段**（含视频）的 shape/dtype 一致，以及 ``batch_size`` 一致。任一不一致
        都会导致 collator 把不同布局的样本拼进同一 batch 而失败或产生语义错误。
        """
        first = self._datasets[0]
        first_field_specs = getattr(
            getattr(first, "sample_cache", None), "field_specs", None
        )
        first_batch = getattr(first, "batch_size", None)

        for i, ds in enumerate(self._datasets):
            specs = getattr(getattr(ds, "sample_cache", None), "field_specs", None)
            if specs is None or first_field_specs is None:
                continue  # 无 schema 信息时跳过（非 RollingShardedDataset 的轻量 fake）
            # 全部字段（含 video.*）的 shape/dtype 必须一致。
            if set(specs) != set(first_field_specs):
                raise ValueError(
                    "composite dataset admission failed: dataset "
                    f"{i} field set mismatch: {sorted(specs)} != "
                    f"{sorted(first_field_specs)}"
                )
            for key, spec in first_field_specs.items():
                if specs[key] != spec:
                    raise ValueError(
                        f"composite dataset admission failed: dataset {i} field "
                        f"{key!r} schema mismatch: {specs[key]} != {spec}"
                    )
            # batch_size 必须一致（几何/对齐约束）。
            ds_batch = getattr(ds, "batch_size", None)
            if first_batch is not None and ds_batch is not None and ds_batch != first_batch:
                raise ValueError(
                    "composite dataset admission failed: batch_size mismatch: "
                    f"{ds_batch} != {first_batch}"
                )

    def set_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError(f"epoch must be non-negative, got {epoch}")
        self._shared_epoch.fill_(epoch)
        for ds in self._datasets:
            ds.set_epoch(epoch)

    def _current_epoch(self) -> int:
        shared = getattr(self, "_shared_epoch", None)
        return int(shared.item()) if shared is not None else 0

    def __iter__(self):
        epoch = self._current_epoch()
        next_local_epoch = getattr(self, "_next_local_epoch", None)
        if next_local_epoch is not None:
            epoch = max(epoch, next_local_epoch)
        self._next_local_epoch = epoch + 1

        # 确定性换序：seed + epoch 决定本 epoch 的子数据集消费顺序。
        order = np.random.default_rng(self._seed + epoch).permutation(len(self._datasets))

        for position in order:
            ds_idx = int(position)
            ds = self._datasets[ds_idx]
            ds.set_epoch(epoch)
            for payload in ds:
                yield CompositeSample(dataset_id=ds_idx, payload=payload)

    def __len__(self) -> int:
        """本 rank 在一个复合 epoch 内可交付的样本总数（各子数据集之和）。"""
        return sum(len(ds) for ds in self._datasets)

    def close(self) -> None:
        """关闭所有子数据集的 rolling reader；单个失败不影响其余子集。"""
        errors = []
        for ds in self._datasets:
            close = getattr(ds, "close", None)
            if close is None:
                continue
            try:
                close()
            except BaseException as error:  # noqa: BLE001 - 收尾失败需汇总而非中断
                errors.append(error)
        if errors:
            raise errors[0]
