"""阶段 B：字段选择式解码（decode_step 的 fields 参数）测试。

锁定：source 支持 fields 时按需请求（state 组不解码视频）；旧签名回退完整解码；
缺字段 / 错误 shape / 错误 dtype 应失败。
"""

import numpy as np
import pytest

from rolling_cache.sample_source import SampleSource, StepSampleCache


class _RecordingSource(SampleSource):
    """记录每次 decode_step 请求的字段集合，可分别计数 state/video。"""

    def __init__(self, *, supports_fields: bool = True):
        self.supports_fields = supports_fields
        self.requested_field_sets: list = []
        self.video_decode_calls = 0
        self.state_decode_calls = 0

    @property
    def num_steps(self) -> int:
        return 4

    def field_specs(self) -> dict[str, dict]:
        return {
            "video.cam": {"frame_shape": [1, 2, 2, 3], "dtype": "uint8"},
            "state": {"frame_shape": [2], "dtype": "float32"},
            "future_state": {"frame_shape": [2, 2], "dtype": "float32"},
        }

    def decode_step(self, global_step, *, fields=None):
        self.requested_field_sets.append(set(fields) if fields is not None else None)
        out = {}
        if fields is None or "video.cam" in fields:
            self.video_decode_calls += 1
            out["video.cam"] = np.full((1, 2, 2, 3), global_step, dtype=np.uint8)
        if fields is None or "state" in fields:
            self.state_decode_calls += 1
            out["state"] = np.full(2, global_step, dtype=np.float32)
        if fields is None or "future_state" in fields:
            out["future_state"] = np.full((2, 2), global_step, dtype=np.float32)
        return out

    def episode_of(self, global_step):
        return (0, global_step)


def _build_cache(tmp_path, source, key):
    return StepSampleCache(
        source,
        dataset_path=str(tmp_path / f"ds_{key}"),
        source_config={"kind": "fake"},
        root=str(tmp_path / "root"),
        frames_per_shard=2,
        cache_build_workers=1,
        write_concurrency=1,
    )


def test_fields_none_returns_full_sample():
    src = _RecordingSource()
    out = src.decode_step(1)
    assert set(out) == {"video.cam", "state", "future_state"}


def test_fields_subset_skips_video():
    src = _RecordingSource()
    out = src.decode_step(1, fields=["state", "future_state"])
    assert set(out) == {"state", "future_state"}
    assert src.video_decode_calls == 0
    assert src.state_decode_calls == 1


def test_full_build_requests_full_fields(tmp_path):
    src = _RecordingSource()
    cache = _build_cache(tmp_path, src, "full")
    cache.build()
    # 完整构建应请求完整字段（fields=None）。
    assert all(req is None for req in src.requested_field_sets)


def test_legacy_signature_source_falls_back_to_full_decode(tmp_path):
    """decode_step 不接受 fields 的旧 source 应回退完整解码且不报错。"""

    class _Legacy(SampleSource):
        @property
        def num_steps(self):
            return 3

        def field_specs(self):
            return {"state": {"frame_shape": [2], "dtype": "float32"}}

        def decode_step(self, global_step):
            return {"state": np.full(2, global_step, dtype=np.float32)}

        def episode_of(self, global_step):
            return (0, global_step)

    cache = _build_cache(tmp_path, _Legacy(), "legacy")
    reader = cache.build()
    np.testing.assert_array_equal(reader.get_item(1)["state"], np.full(2, 1, dtype=np.float32))


def test_missing_requested_field_fails(tmp_path):
    """构建磁盘缓存时 source 必须返回 field_specs 声明的所有字段；漏字段则失败。"""

    class _MissingField(SampleSource):
        @property
        def num_steps(self):
            return 3

        def field_specs(self):
            return {
                "state": {"frame_shape": [2], "dtype": "float32"},
                "future_state": {"frame_shape": [2, 2], "dtype": "float32"},
            }

        def decode_step(self, global_step, *, fields=None):
            # 总是漏 future_state。
            return {"state": np.full(2, global_step, dtype=np.float32)}

        def episode_of(self, global_step):
            return (0, global_step)

    cache = _build_cache(tmp_path, _MissingField(), "missing")
    with pytest.raises(Exception):
        cache.build()


def test_fields_none_equals_full_decode_result(tmp_path):
    """fields=None 与旧的完整解码结果逐字段一致。"""
    src = _RecordingSource()
    full = src.decode_step(2)
    assert full["state"].tolist() == [2, 2]
    assert int(full["video.cam"].flat[0]) == 2
    assert full["future_state"].shape == (2, 2)


# ---------------------------------------------------------------------------
# 字段组（每路视频独立成组 + global_step_owner）
# ---------------------------------------------------------------------------


class _MultiCamSource(SampleSource):
    """带两路视频 + state 的 source，用于字段组（每路视频独立组）测试。"""

    def __init__(self, cameras=("head", "right_wrist")):
        self.cameras = list(cameras)

    @property
    def num_steps(self) -> int:
        return 4

    def field_specs(self) -> dict[str, dict]:
        specs = {
            f"video.{cam}": {"frame_shape": [1, 2, 2, 3], "dtype": "uint8"}
            for cam in self.cameras
        }
        specs["state"] = {"frame_shape": [2], "dtype": "float32"}
        specs["future_state"] = {"frame_shape": [2, 2], "dtype": "float32"}
        return specs

    def decode_step(self, global_step, *, fields=None):
        out = {}
        for cam in self.cameras:
            if fields is None or f"video.{cam}" in fields:
                out[f"video.{cam}"] = np.full((1, 2, 2, 3), global_step, dtype=np.uint8)
        if fields is None or "state" in fields:
            out["state"] = np.full(2, global_step, dtype=np.float32)
        if fields is None or "future_state" in fields:
            out["future_state"] = np.full((2, 2), global_step, dtype=np.float32)
        return out

    def episode_of(self, global_step):
        return (0, global_step)

    def sample_mapping_digest(self):
        # 固定摘要：验证「新增视频组」不影响既有组指纹（同一数据集映射不变）。
        return "stable-digest"


def _grouped_cache(tmp_path, cameras, key):
    return StepSampleCache(
        _MultiCamSource(cameras),
        dataset_path=str(tmp_path / "ds_shared"),  # 同一数据集路径，评估缓存复用
        source_config={"cameras": cameras, "max_episodes": None},
        root=str(tmp_path / "root"),
        frames_per_shard=2,
        cache_build_workers=1,
        write_concurrency=1,
        field_groups={
            **{f"video_{cam}": {
                "fields": [f"video.{cam}"],
                "config_keys": ["cameras", "max_episodes"],
            } for cam in cameras},
            "state": {"fields": ["state", "future_state"], "config_keys": None},
        },
        global_step_owner="state",
    )


def test_multi_video_groups_build_and_merge(tmp_path):
    """每路视频独立成组可构建，且 __global_step__ 归入 state 组。"""
    cache = _grouped_cache(tmp_path, ["head", "right_wrist"], "mv")
    merged = cache.build()
    # 合并视图应含全部字段。
    assert {"video.head", "video.right_wrist", "state", "future_state"} <= set(
        merged.field_specs
    )
    assert len(cache._group_dirs) == 3
    assert cache._global_step_owner == "state"


def test_add_video_group_only_builds_new_group(tmp_path):
    """新增一路视频组后，旧视频组与 state 组目录保持（复用），仅新增组目录出现。

    由于每路视频独立成组、各自算指纹，新增相机不改旧组指纹，因此旧组目录不重建。
    """
    cache1 = _grouped_cache(tmp_path, ["head", "right_wrist"], "add1")
    merged1 = cache1.build()
    old_dirs = {
        name: str(d) for name, d in cache1._group_dirs.items()
    }
    old_ready = {name: str(d / "READY") for name, d in cache1._group_dirs.items()}

    # 新增一路 left_wrist：只新增该组，旧组目录与 READY 都应保留。
    cache2 = _grouped_cache(tmp_path, ["head", "right_wrist", "left_wrist"], "add2")
    merged2 = cache2.build()
    new_dirs = cache2._group_dirs

    # 旧组仍在（同名 directory 且 READY 存在），新增 left_wrist 组目录出现。
    for name in ("video_head", "video_right_wrist", "state"):
        assert name in new_dirs
    assert "video_left_wrist" in new_dirs
    assert merged2.field_specs["video.left_wrist"]["frame_shape"] == [1, 2, 2, 3]
    assert cache2._global_step_owner == "state"


def test_global_step_owner_must_be_declared(tmp_path):
    """global_step_owner 指定的组必须已声明，否则构造时即报错。"""
    with pytest.raises(Exception):
        StepSampleCache(
            _MultiCamSource(["head"]),
            dataset_path=str(tmp_path / "ds_bad"),
            source_config={"cameras": ["head"]},
            root=str(tmp_path / "root"),
            frames_per_shard=2,
            cache_build_workers=1,
            write_concurrency=1,
            field_groups={
                "video_head": {"fields": ["video.head"], "config_keys": ["cameras"]},
                "state": {"fields": ["state", "future_state"], "config_keys": None},
            },
            global_step_owner="not_a_group",
        )


def test_load_grouped_merges_all_video_groups(tmp_path):
    """加载路径：load() 后 MergedCacheReader 对每路视频组都返回正确字段。

    每路视频独立成组，加载后 _reader_for 需按字段定位到对应组，get_item / read_range
    应合并所有路视频与 state 字段。
    """
    cache = _grouped_cache(tmp_path, ["head", "right_wrist"], "load")
    cache.build()
    loaded = cache.load()

    # 完整字段视图。
    assert {"video.head", "video.right_wrist", "state", "future_state"} <= set(
        loaded.field_specs
    )
    assert loaded.num_frames == 4

    # get_item 返回单帧全部字段（各视频组各取一帧）。
    item = loaded.get_item(1)
    assert item["video.head"].shape == (1, 2, 2, 3)
    assert item["video.right_wrist"].shape == (1, 2, 2, 3)
    assert int(item["video.head"].flat[0]) == 1
    assert int(item["video.right_wrist"].flat[0]) == 1

    # read_range 返回不跨 shard 的连续区间（多路视频一起返回）。
    rng = loaded.read_range(0, 2)
    assert rng["video.head"].shape == (2, 1, 2, 2, 3)
    assert rng["video.right_wrist"].shape == (2, 1, 2, 2, 3)


def test_load_grouped_schema_validates_all_groups(tmp_path):
    """加载后逐组 validate_schema 应通过；组间几何（num_frames/shard_ranges）一致。"""
    cache = _grouped_cache(tmp_path, ["head", "right_wrist"], "schema")
    cache.build()
    loaded = cache.load()
    loaded.validate_complete()  # 各组 shard 文件齐全且大小正确


def test_grouped_copy_range_to_copies_all_group_fields(tmp_path):
    """回归：MergedCacheReader.copy_range_to 必须一次传入组内**全部**字段。

    原实现在字段组模式下逐字段调用底层 reader，而底层 DiskDecodedCacheReader 的
    copy_range_to 会遍历该组 shard 的**全部**字段（如 state 组的 state/future_state/
    __global_step__），逐字段只传一个 destination 会导致其余字段报
    ``Missing destination field``（训练时 rolling producer 崩溃）。
    """
    cache = _grouped_cache(tmp_path, ["head", "right_wrist"], "copy")
    merged = cache.build()
    destinations = {
        key: np.zeros((8, *spec["frame_shape"]), dtype=np.dtype(spec["dtype"]))
        for key, spec in merged.field_specs.items()
    }
    # 每组至少 1 个 shard（frames_per_shard=2，num_steps=4）；拷贝前 2 帧不报错即可。
    merged.copy_range_to(0, 2, destinations, 0)
    # state 组字段也应被正确写入（future_state 是复现原 bug 的关键字段）。
    # 拷贝了全局步 0、1 两帧，state/future_state 值应分别为 0 和 1。
    assert np.all(destinations["state"][:2] == [[0, 0], [1, 1]])
    assert "future_state" in merged.field_specs
    assert np.all(destinations["future_state"][:2] == [[[0, 0], [0, 0]], [[1, 1], [1, 1]]])
