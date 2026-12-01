"""SampleSource 协议、StepSampleCache 默认值与 get_dataset_statistics 契约兜底的测试。"""

import numpy as np

from rolling_cache import SampleSource, StepSampleCache
from rolling_cache.geometry import (
    DEFAULT_BUILD_WORKERS,
    DEFAULT_CAPACITY_SAFETY_FACTOR,
    DEFAULT_FRAMES_PER_SHARD,
    DEFAULT_OPEN_SHARD_CACHE_SIZE,
    DEFAULT_WRITE_CONCURRENCY,
)


class _MinimalSource(SampleSource):
    """一个极简、不含视频的 SampleSource，仅用于契约测试。"""

    @property
    def num_steps(self) -> int:
        return 3

    def field_specs(self) -> dict[str, dict]:
        return {"state": {"frame_shape": [2], "dtype": "float32"}}

    def decode_step(self, global_step: int) -> dict[str, np.ndarray]:
        return {"state": np.zeros(2, dtype=np.float32) + global_step}

    def episode_of(self, global_step: int) -> tuple[int, int]:
        return (0, global_step)


def test_minimal_source_satisfies_protocol():
    src = _MinimalSource()
    assert src.num_steps == 3
    assert src.field_specs() == {"state": {"frame_shape": [2], "dtype": "float32"}}
    assert src.decode_step(1)["state"].tolist() == [1.0, 1.0]
    assert src.episode_of(2) == (0, 2)


def test_get_dataset_statistics_defaults_to_empty_dict():
    """未重写 get_dataset_statistics 的 SampleSource 调用它必须不抛异常。"""
    src = _MinimalSource()
    assert src.get_dataset_statistics() == {}


def test_step_sample_cache_defaults_follow_constants():
    """StepSampleCache 必须使用共享的 DEFAULT_* 常量，而非字面量。"""
    src = _MinimalSource()
    cache = StepSampleCache(
        src,
        dataset_path="/tmp/does_not_matter",
        source_config={"a": 1},
        root="/tmp/does_not_matter_root",
    )
    assert cache.builder.frames_per_shard == DEFAULT_FRAMES_PER_SHARD
    assert cache.builder.cache_build_workers == DEFAULT_BUILD_WORKERS
    assert cache.builder.open_shard_cache_size == DEFAULT_OPEN_SHARD_CACHE_SIZE
    assert cache.builder.capacity_safety_factor == DEFAULT_CAPACITY_SAFETY_FACTOR
    assert cache.builder.write_concurrency == DEFAULT_WRITE_CONCURRENCY
