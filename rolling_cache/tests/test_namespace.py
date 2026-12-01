"""阶段 D：rolling reader 消费 MergedCacheReader 与 namespace 隔离测试。"""

import numpy as np
import pytest

from rolling_cache import MergedCacheReader, StepSampleCache
from rolling_cache.disk_cache import DiskDecodedCacheReader
from rolling_cache.rolling_cache import RollingDecodedCacheReader


class _GroupedSource:
    def __init__(self, num_steps: int = 16, mapping: str = "m0"):
        self.n = num_steps
        self.mapping = mapping

    @property
    def num_steps(self):
        return self.n

    def sample_mapping_digest(self):
        return self.mapping

    def field_specs(self):
        return {
            "video.cam": {"frame_shape": [1, 2, 2, 3], "dtype": "uint8"},
            "state": {"frame_shape": [2], "dtype": "float32"},
        }

    def decode_step(self, global_step, *, fields=None):
        out = {}
        if fields is None or "video.cam" in fields:
            out["video.cam"] = np.full((1, 2, 2, 3), global_step, dtype=np.uint8)
        if fields is None or "state" in fields:
            out["state"] = np.full(2, global_step, dtype=np.float32)
        return out

    def episode_of(self, global_step):
        return (0, global_step)


GROUPS = {
    "shared": {"fields": ["video.cam"], "config_keys": ["cameras"]},
    "state": {"fields": ["state"], "config_keys": ["state_indices"]},
}
CONFIG = {"cameras": ["cam"], "state_indices": [0, 1]}


def _merged_reader(tmp_path):
    cache = StepSampleCache(
        _GroupedSource(),
        dataset_path=str(tmp_path / "ds"),
        source_config=CONFIG,
        root=str(tmp_path / "root"),
        frames_per_shard=8,
        cache_build_workers=1,
        write_concurrency=1,
        field_groups=GROUPS,
    )
    return cache, cache.build()


def test_merged_reader_exposes_rolling_contract(tmp_path):
    cache, merged = _merged_reader(tmp_path)
    # rolling 层依赖的接口。
    assert isinstance(merged, MergedCacheReader)
    assert merged.num_frames == 16
    assert merged.manifest["frames_per_shard"] == 8
    assert merged.manifest["shard_layout"] == "strict"
    assert "frames_per_shard" in merged.manifest
    assert "shard_ranges" in merged.manifest
    assert set(merged.field_specs) >= {"video.cam", "state", "__global_step__"}
    # 字段齐全、行号一致。
    item = merged.get_item(3)
    assert int(item["__global_step__"][0]) == 3
    np.testing.assert_array_equal(item["state"], np.full(2, 3, dtype=np.float32))


def test_rolling_reader_consumes_merged_reader(tmp_path):
    cache, merged = _merged_reader(tmp_path)
    reader = RollingDecodedCacheReader(
        merged,
        batch_size=2,
        window_size=4,
        num_loaders=2,
        namespace="test-ns",
    )
    assert reader is not None
    assert reader._schema_digest()


def test_namespace_isolates_shm_root(tmp_path):
    _, merged = _merged_reader(tmp_path)
    r1 = RollingDecodedCacheReader(
        merged, batch_size=2, window_size=4, num_loaders=2, namespace="ds-a"
    )
    r2 = RollingDecodedCacheReader(
        merged, batch_size=2, window_size=4, num_loaders=2, namespace="ds-b"
    )
    assert r1._resolve_shm_root("/dev/shm", "ds-a") != r2._resolve_shm_root("/dev/shm", "ds-b")
    # 相同 namespace 应该落到相同目录。
    assert r1._resolve_shm_root("/dev/shm", "ds-a") == r2._resolve_shm_root("/dev/shm", "ds-a")


def test_default_namespace_falls_back_to_cache_dir_name(tmp_path):
    """未显式给 namespace 时回退到 cache_dir 最后一节名称（单数据集兼容）。"""
    cache, merged = _merged_reader(tmp_path)
    r = RollingDecodedCacheReader(merged, batch_size=2, window_size=4, num_loaders=2)
    # 不抛异常即通过（回退路径需要 disk_reader.cache_dir 存在）。
    assert r._resolve_shm_root("/dev/shm") is not None
