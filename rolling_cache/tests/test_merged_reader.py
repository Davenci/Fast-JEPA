"""阶段 C：字段组缓存 + MergedCacheReader 的测试。

锁定：分组构建生成组/组合 manifest 与 READY；merged reader 字段行号一致；
几何/映射不一致时加载失败；单组模式仍返回兼容 reader。
"""

import numpy as np
import pytest

from rolling_cache import StepSampleCache
from rolling_cache.disk_cache import (
    DecodedCacheSchemaError,
    DecodedCacheValidationError,
    DiskDecodedCacheReader,
    MergedCacheReader,
)


class _GroupedSource:
    """含 video + state + future_state 的确定性 source，支持 fields。"""

    def __init__(self, num_steps: int = 6, mapping: str = "m0"):
        self.n = num_steps
        self.mapping = mapping
        self.video_calls = 0
        self.state_calls = 0

    @property
    def num_steps(self):
        return self.n

    def sample_mapping_digest(self):
        return self.mapping

    def field_specs(self):
        return {
            "video.cam": {"frame_shape": [1, 2, 2, 3], "dtype": "uint8"},
            "state": {"frame_shape": [2], "dtype": "float32"},
            "future_state": {"frame_shape": [2, 2], "dtype": "float32"},
        }

    def decode_step(self, global_step, *, fields=None):
        out = {}
        if fields is None or "video.cam" in fields:
            self.video_calls += 1
            out["video.cam"] = np.full((1, 2, 2, 3), global_step, dtype=np.uint8)
        if fields is None or "state" in fields:
            self.state_calls += 1
            out["state"] = np.full(2, global_step, dtype=np.float32)
        if fields is None or "future_state" in fields:
            out["future_state"] = np.full((2, 2), global_step, dtype=np.float32)
        return out

    def episode_of(self, global_step):
        return (0, global_step)


GROUPS = {
    "shared": {"fields": ["video.cam"], "config_keys": ["cameras"]},
    "state": {"fields": ["state", "future_state"], "config_keys": ["state_indices"]},
}


def _make(tmp_path, source=None, groups=GROUPS, config=None, **kw):
    source = source or _GroupedSource()
    config = config or {"cameras": ["cam"], "state_indices": [0, 1]}
    return StepSampleCache(
        source,
        dataset_path=str(tmp_path / "ds"),
        source_config=config,
        root=str(tmp_path / "root"),
        frames_per_shard=3,
        cache_build_workers=1,
        write_concurrency=1,
        field_groups=groups,
        **kw,
    )


def test_grouped_build_writes_manifests_and_ready(tmp_path):
    cache = _make(tmp_path)
    reader = cache.build()
    assert (cache.cache_dir / "cache_manifest.json").is_file()
    assert (cache.cache_dir / "READY").is_file()
    # 每组目录应存在 manifest + READY。
    for name, gdir in cache._group_dirs.items():
        assert (gdir / "manifest.json").is_file()
        assert (gdir / "READY").is_file()
    assert isinstance(reader, MergedCacheReader)


def test_merged_get_item_returns_full_row(tmp_path):
    cache = _make(tmp_path)
    reader = cache.build()
    item = reader.get_item(2)
    assert set(item) == {"video.cam", "state", "future_state", "__global_step__"}
    assert int(item["__global_step__"][0]) == 2
    np.testing.assert_array_equal(item["state"], np.full(2, 2, dtype=np.float32))
    assert int(item["video.cam"].flat[0]) == 2


def test_merged_read_range_matches_get_item(tmp_path):
    cache = _make(tmp_path)
    reader = cache.build()
    rng = reader.read_range(0, 3)
    assert rng["state"].shape == (3, 2)
    for i in range(3):
        np.testing.assert_array_equal(rng["state"][i], np.full(2, i, dtype=np.float32))


def test_video_not_decoded_when_building_state_group(tmp_path):
    """构建 state 组不触发视频解码（字段级复用的核心收益）。"""
    src = _GroupedSource()
    cache = _make(tmp_path, source=src)
    cache.build()
    # 视频仅在 shared 组被解码；state 组不解码视频。
    # 完整断言：构建期间 video.cam 只被请求一次（shared 组），state/future 只在 state 组。
    assert src.video_calls > 0  # shared 组解码了视频
    # 关键：state 组的 decode 不得请求 video 字段 —— 通过 fields 机制保证。
    # 这里用调用计数验证总量：video 调用数应等于 num_steps（每个 step 一次），
    # 而不是 num_steps × 2（若 state 组也解码视频）。
    assert src.video_calls == src.n


def test_num_frames_mismatch_fails(tmp_path):
    cache = _make(tmp_path, source=_GroupedSource(num_steps=6))
    cache.build()
    # 用不同 num_steps 的 source 重载同一组合目录。
    cache2 = _make(tmp_path, source=_GroupedSource(num_steps=9))
    with pytest.raises(DecodedCacheSchemaError):
        cache2.build()


def test_mapping_digest_change_creates_new_group_dir(tmp_path):
    """mapping digest 变化应产生新的组目录（安全重建），而非命中旧目录报错。"""
    cache = _make(tmp_path, source=_GroupedSource(mapping="m0"))
    cache.build()
    shared0 = cache._group_dirs["shared"]

    cache2 = _make(tmp_path, source=_GroupedSource(mapping="m1"))
    # mapping 进入组指纹 → 组目录不同，正常构建新组成功。
    assert cache2._group_dirs["shared"] != shared0
    reader = cache2.build()
    assert reader.num_frames == 6


def test_delete_group_ready_fails(tmp_path):
    cache = _make(tmp_path)
    cache.build()
    # 删除一个组的 READY → merged 加载失败。
    gdir = cache._group_dirs["state"]
    (gdir / "READY").unlink()
    with pytest.raises(DecodedCacheValidationError):
        cache.load()


def test_delete_combo_ready_fails(tmp_path):
    cache = _make(tmp_path)
    cache.build()
    (cache.cache_dir / "READY").unlink()
    with pytest.raises(DecodedCacheValidationError, match="READY"):
        cache.load()


def test_tampered_combo_manifest_fails(tmp_path):
    """篡改组合 manifest 内容应导致 load 失败（逐字段校验）。"""
    import json

    cache = _make(tmp_path)
    cache.build()
    manifest_path = cache.cache_dir / "cache_manifest.json"
    stored = json.loads(manifest_path.read_text())
    # 篡改 num_frames，模拟合法 JSON 的意外/恶意改动。
    stored["num_frames"] = 99999
    manifest_path.write_text(json.dumps(stored))
    with pytest.raises(DecodedCacheSchemaError):
        cache.load()


def test_tampered_combo_manifest_group_digest_fails(tmp_path):
    """篡改组合 manifest 里组的 digest 字段应导致 load 失败（逐字段校验）。"""
    import json

    cache = _make(tmp_path)
    cache.build()
    manifest_path = cache.cache_dir / "cache_manifest.json"
    stored = json.loads(manifest_path.read_text())
    # 篡改组 digest：合法 JSON，但装配关系被改变。
    first_group = next(iter(stored["groups"]))
    stored["groups"][first_group]["digest"] = "deadbeef"
    manifest_path.write_text(json.dumps(stored))
    with pytest.raises(DecodedCacheSchemaError):
        cache.load()


def test_duplicate_field_across_groups_fails(tmp_path):
    """字段跨组重复应失败。"""
    bad_groups = {
        "a": {"fields": ["video.cam", "state"], "config_keys": ["cameras"]},
        "b": {"fields": ["state", "future_state"], "config_keys": ["state_indices"]},
    }
    with pytest.raises(Exception):
        _make(tmp_path, groups=bad_groups)


def test_single_group_still_returns_disk_reader(tmp_path):
    """不传 field_groups 时仍返回 DiskDecodedCacheReader（兼容）。"""
    cache = StepSampleCache(
        _GroupedSource(),
        dataset_path=str(tmp_path / "fake_dataset"),
        source_config={"kind": "fake"},
        root=str(tmp_path / "cache_root"),
        frames_per_shard=3,
        cache_build_workers=1,
        write_concurrency=1,
    )
    reader = cache.build()
    assert isinstance(reader, DiskDecodedCacheReader)
    assert not isinstance(reader, MergedCacheReader)


def test_state_group_config_change_reuses_shared(tmp_path):
    """改 state 配置（不改变 mapping）应复用 shared 组目录，仅 state 组目录变。"""
    src = _GroupedSource()
    cache = _make(tmp_path, source=src, config={"cameras": ["cam"], "state_indices": [0, 1]})
    cache.build()
    shared_digest = cache._group_digs["shared"]

    src2 = _GroupedSource(mapping="m0")
    cache2 = _make(
        tmp_path, source=src2, config={"cameras": ["cam"], "state_indices": [0, 1, 2]}
    )
    # state_indices 变了 → 但 state_indices 属于 state 组 config，shared 组 config 只含 cameras。
    assert cache2._group_digs["shared"] == shared_digest
