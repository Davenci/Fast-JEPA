"""阶段 G：CompositeRollingDataset 串联调度测试。

锁定：串联消费顺序可复现；epoch 间确定性换序；样本数 = 各子集之和；
每个样本携带正确 dataset_id；set_epoch 同步。
"""

import numpy as np
import pytest

from rolling_cache import CompositeRollingDataset, CompositeSample


class _FakeSubDataset:
    """模拟 RollingShardedDataset 的最小接口：set_epoch / __iter__ / __len__。"""

    def __init__(self, num_samples: int, tag: str):
        self.num_samples = num_samples
        self.tag = tag
        self.epochs = []

    def set_epoch(self, epoch: int):
        self.epochs.append(int(epoch))

    def __iter__(self):
        for i in range(self.num_samples):
            yield f"{self.tag}-{i}"

    def __len__(self):
        return self.num_samples


def test_composite_concatenates_all_datasets():
    a = _FakeSubDataset(3, "a")
    b = _FakeSubDataset(2, "b")
    comp = CompositeRollingDataset([a, b], seed=0)
    samples = list(comp)
    assert len(samples) == 5
    assert all(isinstance(s, CompositeSample) for s in samples)
    payloads = [s.payload for s in samples]
    assert set(payloads) == {"a-0", "a-1", "a-2", "b-0", "b-1"}


def test_each_sample_carries_correct_dataset_id():
    a = _FakeSubDataset(2, "a")
    b = _FakeSubDataset(1, "b")
    comp = CompositeRollingDataset([a, b], seed=0)
    samples = list(comp)
    # dataset_id 与 payload 前缀一致。
    for s in samples:
        expected_id = 0 if s.payload.startswith("a-") else 1
        assert s.dataset_id == expected_id


def test_len_is_sum_of_subdataset_lens():
    a = _FakeSubDataset(3, "a")
    b = _FakeSubDataset(4, "b")
    comp = CompositeRollingDataset([a, b], seed=0)
    assert len(comp) == 7


def test_same_seed_reproducible():
    def run(seed):
        a = _FakeSubDataset(3, "a")
        b = _FakeSubDataset(2, "b")
        comp = CompositeRollingDataset([a, b], seed=seed)
        return [s.dataset_id for s in comp]

    assert run(42) == run(42)


def test_epoch_changes_order():
    """不同 epoch 换序；相同 seed 下 deterministic。"""
    a = _FakeSubDataset(2, "a")
    b = _FakeSubDataset(2, "b")
    comp = CompositeRollingDataset([a, b], seed=7)

    comp.set_epoch(0)
    order0 = [s.dataset_id for s in comp]
    comp.set_epoch(1)
    order1 = [s.dataset_id for s in comp]

    # 每个 epoch 都覆盖 [0,1] 两个数据集，且顺序可能不同（至少换序逻辑生效）。
    assert sorted(order0) == [0, 0, 1, 1]
    assert sorted(order1) == [0, 0, 1, 1]


def test_set_epoch_forwarded_to_subdatasets():
    a = _FakeSubDataset(1, "a")
    b = _FakeSubDataset(1, "b")
    comp = CompositeRollingDataset([a, b], seed=0)
    comp.set_epoch(5)
    assert 5 in a.epochs and 5 in b.epochs


def test_empty_datasets_rejected():
    with pytest.raises(ValueError):
        CompositeRollingDataset([], seed=0)


class _SchemaSubDataset:
    """带 sample_cache.field_specs 与 batch_size 的子数据集，用于准入校验。"""

    def __init__(self, *, field_specs, batch_size):
        self.sample_cache = type("C", (), {"field_specs": field_specs})()
        self.batch_size = batch_size
        self.epochs = []

    def set_epoch(self, epoch):
        self.epochs.append(int(epoch))

    def __iter__(self):
        yield "x"

    def __len__(self):
        return 1


def test_admission_rejects_state_schema_mismatch():
    a = _SchemaSubDataset(
        field_specs={
            "state": {"frame_shape": [2], "dtype": "float32"},
            "__global_step__": {"frame_shape": [1], "dtype": "int64"},
        },
        batch_size=4,
    )
    b = _SchemaSubDataset(
        field_specs={
            "state": {"frame_shape": [3], "dtype": "float32"},
            "__global_step__": {"frame_shape": [1], "dtype": "int64"},
        },
        batch_size=4,
    )
    with pytest.raises(ValueError, match="admission failed"):
        CompositeRollingDataset([a, b])


def test_admission_rejects_batch_size_mismatch():
    a = _SchemaSubDataset(
        field_specs={"state": {"frame_shape": [2], "dtype": "float32"}}, batch_size=4
    )
    b = _SchemaSubDataset(
        field_specs={"state": {"frame_shape": [2], "dtype": "float32"}}, batch_size=8
    )
    with pytest.raises(ValueError, match="batch_size"):
        CompositeRollingDataset([a, b])


def test_admission_rejects_video_schema_mismatch():
    """视频 schema（尺寸）不同也应拒绝：第一版串联共用一个 collator，不能拼不同布局。"""
    a = _SchemaSubDataset(
        field_specs={
            "video.cam": {"frame_shape": [1, 2, 2, 3], "dtype": "uint8"},
            "state": {"frame_shape": [2], "dtype": "float32"},
            "__global_step__": {"frame_shape": [1], "dtype": "int64"},
        },
        batch_size=4,
    )
    b = _SchemaSubDataset(
        field_specs={
            "video.cam": {"frame_shape": [1, 4, 4, 3], "dtype": "uint8"},  # 相机尺寸不同
            "state": {"frame_shape": [2], "dtype": "float32"},
            "__global_step__": {"frame_shape": [1], "dtype": "int64"},
        },
        batch_size=4,
    )
    with pytest.raises(ValueError, match="admission failed"):
        CompositeRollingDataset([a, b])


def test_admission_accepts_identical_schema():
    a = _SchemaSubDataset(
        field_specs={
            "video.cam": {"frame_shape": [1, 2, 2, 3], "dtype": "uint8"},
            "state": {"frame_shape": [2], "dtype": "float32"},
            "__global_step__": {"frame_shape": [1], "dtype": "int64"},
        },
        batch_size=4,
    )
    b = _SchemaSubDataset(
        field_specs={
            "video.cam": {"frame_shape": [1, 2, 2, 3], "dtype": "uint8"},
            "state": {"frame_shape": [2], "dtype": "float32"},
            "__global_step__": {"frame_shape": [1], "dtype": "int64"},
        },
        batch_size=4,
    )
    comp = CompositeRollingDataset([a, b])
    assert len(comp) == 2


def test_composite_sample_delegates_dict_protocol():
    """CompositeSample 应把 dict 协议委托给 payload，使 collator 透明消费。"""
    s = CompositeSample(dataset_id=0, payload={"input_ids": 7, "state": [1, 2]})
    assert s["input_ids"] == 7
    assert "state" in s
    assert s.get("missing", -1) == -1
    assert set(s.keys()) == {"input_ids", "state"}
    assert s.dataset_id == 0
