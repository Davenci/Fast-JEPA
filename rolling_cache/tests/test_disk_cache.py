"""磁盘缓存端到端往返测试（用假的、不含视频的 SampleSource）。

这些测试覆盖磁盘缓存的完整 build -> load -> get_item 路径，无需真实
LeRobot 数据集，锁定往返不变量。
"""

import numpy as np
import pytest

from rolling_cache import StepSampleCache
from rolling_cache.disk_cache import DecodedCacheSchemaError, DiskDecodedCacheReader


class _FakeSource:
    """确定性 source：state[i] = [i, i+1]，num_steps = 6。"""

    def __init__(self):
        self._n = 6

    @property
    def num_steps(self) -> int:
        return self._n

    def field_specs(self) -> dict[str, dict]:
        return {"state": {"frame_shape": [2], "dtype": "float32"}}

    def decode_step(self, global_step: int) -> dict[str, np.ndarray]:
        return {"state": np.array([global_step, global_step + 1], dtype=np.float32)}

    def episode_of(self, global_step: int) -> tuple[int, int]:
        return (0, global_step)


@pytest.fixture
def built_reader(tmp_path) -> DiskDecodedCacheReader:
    source = _FakeSource()
    cache = StepSampleCache(
        source,
        dataset_path=str(tmp_path / "fake_dataset"),
        source_config={"kind": "fake"},
        root=str(tmp_path / "cache_root"),
        frames_per_shard=3,
        cache_build_workers=1,
        write_concurrency=1,
    )
    return cache.build()


def test_build_produces_reader_with_num_frames(built_reader):
    assert built_reader.num_frames == 6


def test_roundtrip_values_and_global_step(built_reader):
    for idx in range(6):
        item = built_reader.get_item(idx)
        # state 往返
        np.testing.assert_array_equal(item["state"], np.array([idx, idx + 1], dtype=np.float32))
        # 保留的 __global_step__ 伴生字段
        assert int(item["__global_step__"][0]) == idx


def test_get_item_out_of_range(built_reader):
    with pytest.raises(IndexError):
        built_reader.get_item(6)
    with pytest.raises(IndexError):
        built_reader.get_item(-1)


def test_read_range_matches_get_item(built_reader):
    rng = built_reader.read_range(0, 3)
    assert rng["state"].shape == (3, 2)
    np.testing.assert_array_equal(rng["state"][0], np.array([0, 1], dtype=np.float32))
    np.testing.assert_array_equal(rng["state"][2], np.array([2, 3], dtype=np.float32))


def test_read_range_cannot_cross_shard(built_reader):
    # frames_per_shard=3 -> shards [0,3), [3,6)。[0,4) 跨越边界。
    from rolling_cache.disk_cache import DecodedCacheError

    with pytest.raises(DecodedCacheError):
        built_reader.read_range(0, 4)


# 不同分片大小下构建 + 读取应一致（参数化边界覆盖）。
@pytest.mark.parametrize("frames_per_shard", [1, 3, 4, 6, 7])
def test_roundtrip_across_shard_sizes(tmp_path, frames_per_shard):
    source = _FakeSource()  # num_steps=6
    cache = StepSampleCache(
        source,
        dataset_path=str(tmp_path / f"ds_{frames_per_shard}"),
        source_config={"kind": "fake"},
        root=str(tmp_path / "root"),
        frames_per_shard=frames_per_shard,
        cache_build_workers=1,
        write_concurrency=1,
    )
    reader = cache.build()
    assert reader.num_frames == 6
    # 每个 shard 大小下的全局步都能正确映射回 state。
    for idx in range(6):
        item = reader.get_item(idx)
        np.testing.assert_array_equal(item["state"], np.array([idx, idx + 1], dtype=np.float32))
        assert int(item["__global_step__"][0]) == idx


def test_build_refuses_on_frames_per_shard_mismatch_when_complete(tmp_path):
    """数据完整（READY 存在）时，若请求的 frames_per_shard 与缓存不一致，应报错而非静默复用。"""
    source = _FakeSource()  # num_steps=6
    root = str(tmp_path / "root")
    dataset_path = str(tmp_path / "fake_dataset")

    # 首次用 frames_per_shard=3 构建（产生 READY）。
    cache1 = StepSampleCache(
        source,
        dataset_path=dataset_path,
        source_config={"kind": "fake"},
        root=root,
        frames_per_shard=3,
        cache_build_workers=1,
        write_concurrency=1,
    )
    cache1.build()

    # 再次用不同的 frames_per_shard=4 构建同一缓存目录：应拒绝并提示。
    cache2 = StepSampleCache(
        source,
        dataset_path=dataset_path,
        source_config={"kind": "fake"},
        root=root,
        frames_per_shard=4,
        cache_build_workers=1,
        write_concurrency=1,
    )
    with pytest.raises(DecodedCacheSchemaError, match="frames_per_shard"):
        cache2.build()

    # 用一致的 frames_per_shard 仍然可以复用，不报错。
    cache3 = StepSampleCache(
        source,
        dataset_path=dataset_path,
        source_config={"kind": "fake"},
        root=root,
        frames_per_shard=3,
        cache_build_workers=1,
        write_concurrency=1,
    )
    reader = cache3.build()
    assert reader.num_frames == 6
