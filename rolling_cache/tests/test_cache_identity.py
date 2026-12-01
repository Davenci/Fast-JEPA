"""阶段 A：缓存身份与 schema 校验的测试。

锁定「已有 READY 缓存不会被错误复用」的安全语义：

- 字段 shape/dtype 变化 → 拒绝加载；
- num_frames / sample_mapping_digest 变化 → 拒绝加载；
- shard 缺失或残留 .tmp → 拒绝加载；
- 未实现 sample_mapping_digest 的 duck-typing source 仍可正常构建（兼容）。
"""

import numpy as np
import pytest

from rolling_cache import StepSampleCache
from rolling_cache.disk_cache import (
    DecodedCacheSchemaError,
    DecodedCacheValidationError,
)


class _StateSource:
    """确定性 source，支持可变的 state_dim 与 mapping digest，用于复用安全断言。"""

    def __init__(self, state_dim: int = 2, num_steps: int = 6, mapping_digest: str = "m0"):
        self.state_dim = state_dim
        self._num_steps = num_steps
        self._mapping_digest = mapping_digest

    @property
    def num_steps(self) -> int:
        return self._num_steps

    def field_specs(self) -> dict[str, dict]:
        return {"state": {"frame_shape": [self.state_dim], "dtype": "float32"}}

    def decode_step(self, global_step: int) -> dict[str, np.ndarray]:
        return {"state": np.full(self.state_dim, global_step, dtype=np.float32)}

    def episode_of(self, global_step: int) -> tuple[int, int]:
        return (0, global_step)

    def sample_mapping_digest(self) -> str:
        return self._mapping_digest


def _build(tmp_path, *, state_dim=2, num_steps=6, mapping="m0"):
    source = _StateSource(state_dim=state_dim, num_steps=num_steps, mapping_digest=mapping)
    cache = StepSampleCache(
        source,
        dataset_path=str(tmp_path / "ds"),
        source_config={"kind": "fake"},
        root=str(tmp_path / "root"),
        frames_per_shard=3,
        cache_build_workers=1,
        write_concurrency=1,
    )
    return cache, source


def test_rebuild_and_reload_are_consistent(tmp_path):
    cache, _ = _build(tmp_path)
    reader = cache.build()
    assert reader.num_frames == 6
    # 再次 load（而非 rebuild）必须得到一致内容。
    reader2 = cache.load()
    for idx in range(6):
        np.testing.assert_array_equal(
            reader2.get_item(idx)["state"],
            np.full(2, idx, dtype=np.float32),
        )
        assert int(reader2.get_item(idx)["__global_step__"][0]) == idx


def test_field_shape_change_refuses_to_reuse_ready(tmp_path):
    cache, _ = _build(tmp_path, state_dim=2)
    cache.build()

    # 同一 dataset_path / source_config，但字段 shape 变了（state_dim 2 -> 3）。
    cache2, _ = _build(tmp_path, state_dim=3)
    with pytest.raises(DecodedCacheSchemaError):
        cache2.build()


def test_field_dtype_change_refuses_to_reuse_ready(tmp_path):
    class _FloatSource(_StateSource):
        def field_specs(self):
            return {"state": {"frame_shape": [2], "dtype": "float64"}}

    source = _FloatSource()
    root = str(tmp_path / "root")
    ds = str(tmp_path / "ds")

    cache1 = StepSampleCache(
        _StateSource(),
        dataset_path=ds,
        source_config={"kind": "fake"},
        root=root,
        frames_per_shard=3,
        cache_build_workers=1,
        write_concurrency=1,
    )
    cache1.build()

    cache2 = StepSampleCache(
        source,
        dataset_path=ds,
        source_config={"kind": "fake"},
        root=root,
        frames_per_shard=3,
        cache_build_workers=1,
        write_concurrency=1,
    )
    with pytest.raises(DecodedCacheSchemaError):
        cache2.build()


def test_num_steps_change_refuses_to_reuse_ready(tmp_path):
    cache, _ = _build(tmp_path, num_steps=6)
    cache.build()

    cache2, _ = _build(tmp_path, num_steps=9)
    with pytest.raises(DecodedCacheSchemaError):
        cache2.build()


def test_mapping_digest_change_refuses_to_reuse_ready(tmp_path):
    cache, _ = _build(tmp_path, mapping="m0")
    cache.build()

    cache2, _ = _build(tmp_path, mapping="m1")
    with pytest.raises(DecodedCacheSchemaError):
        cache2.build()


def test_missing_shard_refuses_to_load(tmp_path):
    cache, _ = _build(tmp_path)
    cache.build()
    # 删除一个 shard 文件后，load 必须拒绝。
    shard_dir = cache.cache_dir / "state"
    shard = shard_dir / "shard-000000.dat"
    assert shard.is_file()
    shard.unlink()
    with pytest.raises(DecodedCacheValidationError):
        cache.load()


def test_residual_tmp_shard_refuses_to_load(tmp_path):
    cache, _ = _build(tmp_path)
    cache.build()
    # 残留 .tmp 分片应使 load 拒绝（半成品缓存）。
    shard_dir = cache.cache_dir / "state"
    (shard_dir / "shard-000001.dat.tmp").write_bytes(b"\x00")
    with pytest.raises(DecodedCacheValidationError):
        cache.load()


def test_duck_typing_source_without_mapping_digest_still_builds(tmp_path):
    """未实现 sample_mapping_digest 的非 SampleSource source 仍可正常构建与加载。"""

    class _NoDigest:
        @property
        def num_steps(self):
            return 3

        def field_specs(self):
            return {"state": {"frame_shape": [2], "dtype": "float32"}}

        def decode_step(self, global_step):
            return {"state": np.full(2, global_step, dtype=np.float32)}

        def episode_of(self, global_step):
            return (0, global_step)

    cache = StepSampleCache(
        _NoDigest(),
        dataset_path=str(tmp_path / "ds"),
        source_config={"kind": "fake"},
        root=str(tmp_path / "root"),
        frames_per_shard=3,
        cache_build_workers=1,
        write_concurrency=1,
    )
    reader = cache.build()
    assert reader.num_frames == 3
    np.testing.assert_array_equal(reader.get_item(1)["state"], np.full(2, 1, dtype=np.float32))
