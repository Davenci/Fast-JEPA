"""回归：组合缓存 READY 与多 rank 启动的竞态。

背景：磁盘解码缓存只由 rank-0 构建，其余 rank 的启动路径是
「轮询 ``is_ready()`` 到 READY → ``load()``」。如果 rank-0 在**组合已完整、
全部组都复用**的二次构建里仍然先 unlink 组合 READY，其它 rank 就会在
``load()`` 时抛 ``DecodedCacheValidationError: grouped cache missing READY``
（真实训练中表现为多卡启动随机崩溃）。
"""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rolling_cache import DecodedCacheValidationError
from rolling_cache.rolling_dataset import RollingShardedDataset
from rolling_cache.sample_source import SampleSource, StepSampleCache

CAMS = ["head", "wrist"]


class _MultiCamSource(SampleSource):
    """每路相机一个视频组 + 一个 state 组的最小 source。"""

    @property
    def num_steps(self) -> int:
        return 4

    def field_specs(self) -> dict[str, dict]:
        specs = {
            f"video.{cam}": {"frame_shape": [1, 2, 2, 3], "dtype": "uint8"}
            for cam in CAMS
        }
        specs["state"] = {"frame_shape": [2], "dtype": "float32"}
        return specs

    def decode_step(self, global_step, *, fields=None):
        out = {}
        for cam in CAMS:
            if fields is None or f"video.{cam}" in fields:
                out[f"video.{cam}"] = np.full(
                    (1, 2, 2, 3), global_step, dtype=np.uint8
                )
        if fields is None or "state" in fields:
            out["state"] = np.full(2, global_step, dtype=np.float32)
        return out

    def episode_of(self, global_step):
        return (0, global_step)

    def sample_mapping_digest(self) -> str:
        return "stable-digest"

    def field_content_digest(self, fields) -> str:
        return "content-" + ",".join(sorted(fields))


def _grouped_cache(tmp_path) -> StepSampleCache:
    return StepSampleCache(
        _MultiCamSource(),
        dataset_path=str(tmp_path / "ds_shared"),
        source_config={"cameras": CAMS, "max_episodes": None},
        root=str(tmp_path / "root"),
        frames_per_shard=2,
        cache_build_workers=1,
        write_concurrency=1,
        field_groups={
            **{
                f"video_{cam}": {
                    "fields": [f"video.{cam}"],
                    "config_keys": ["cameras", "max_episodes"],
                }
                for cam in CAMS
            },
            "state": {"fields": ["state"], "config_keys": None},
        },
        global_step_owner="state",
    )


def test_grouped_rebuild_keeps_combo_ready_visible(tmp_path, monkeypatch):
    """组合已完整时二次构建不得撤销 READY（组复用判断发生时 READY 必须仍在）。"""
    first = _grouped_cache(tmp_path)
    first.build()

    cache = _grouped_cache(tmp_path)
    assert cache.cache_dir == first.cache_dir
    ready = cache.cache_dir / "READY"
    assert ready.is_file()

    # 记录每次组复用判断时 READY 是否可见：旧实现会在进入复用循环前 unlink。
    observed: list[bool] = []
    for builder in cache._group_builders.values():
        original = builder.is_ready

        def probe(original=original):
            observed.append(ready.is_file())
            return original()

        monkeypatch.setattr(builder, "is_ready", probe)

    cache.build()

    assert observed and all(observed), f"二次构建期间 READY 被撤销: {observed}"
    assert ready.is_file()
    # 复用构建后非 rank-0 的 load() 仍必须成功。
    assert cache.load().num_frames == 4


def test_grouped_rebuild_does_not_break_concurrent_loader(tmp_path):
    """真实竞态路径：rank-0 复用构建期间，其它 rank 的 load() 必须成功。"""
    first = _grouped_cache(tmp_path)
    first.build()

    builder = _grouped_cache(tmp_path)
    loader = _grouped_cache(tmp_path)
    assert builder.cache_dir == loader.cache_dir
    assert loader.is_ready()  # 非 rank-0 轮询命中上一次运行留下的 READY

    original_write = builder._write_combo_manifest_and_ready

    def slow_write(merged):
        time.sleep(0.3)  # 放大 rank-0 的构建窗口，暴露 READY 空窗
        return original_write(merged)

    builder._write_combo_manifest_and_ready = slow_write
    thread = threading.Thread(target=builder.build)
    thread.start()
    try:
        time.sleep(0.05)
        loaded = loader.load()
    finally:
        thread.join()

    assert loaded.num_frames == 4


def test_grouped_rebuild_invalidates_ready_when_group_missing(tmp_path, monkeypatch):
    """组缓存缺失时仍必须先撤销组合 READY，避免其它 rank 读到重建中的组合。"""
    first = _grouped_cache(tmp_path)
    first.build()
    ready = first.cache_dir / "READY"
    assert ready.is_file()

    # 模拟某个组缓存被外部删除：组合装配不再有效，必须失效并重建该组。
    (first._group_dirs["video_wrist"] / "READY").unlink()

    cache = _grouped_cache(tmp_path)
    observed: list[bool] = []
    original_build = cache._group_builders["video_wrist"].build

    def probe():
        observed.append(ready.is_file())
        return original_build()

    monkeypatch.setattr(cache._group_builders["video_wrist"], "build", probe)

    cache.build()

    assert observed == [False], "组缓存缺失时必须在重建前撤销组合 READY"
    assert ready.is_file()  # 重建完成后组合 READY 恢复


class _FakeSampleCache:
    """只实现 ``_load_after_ready`` 所需接口的假缓存。"""

    def __init__(self, cache_dir, *, errors_before_success: int = 0):
        self.cache_dir = cache_dir
        self.errors_before_success = errors_before_success
        self.load_calls = 0

    def is_ready(self) -> bool:
        return True

    def load(self):
        self.load_calls += 1
        if self.load_calls <= self.errors_before_success:
            raise DecodedCacheValidationError(
                f"grouped cache missing READY: {self.cache_dir / 'READY'}"
            )
        return "reader"


def test_load_after_ready_retries_transient_missing_ready(tmp_path, monkeypatch):
    """READY 在「轮询到 → load()」之间被 rank-0 撤销时，非 rank-0 应重试而非崩溃。"""
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    cache = _FakeSampleCache(tmp_path, errors_before_success=1)
    cfg = SimpleNamespace(cache_ready_timeout_s=30.0)

    assert RollingShardedDataset._load_after_ready(cache, cfg) == "reader"
    assert cache.load_calls == 2


def test_load_after_ready_does_not_retry_other_validation_errors(tmp_path, monkeypatch):
    """非「missing READY」的校验错误必须立即抛出，不掩盖缓存损坏。"""
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    cache = _FakeSampleCache(tmp_path)

    def broken_load():
        cache.load_calls += 1
        raise DecodedCacheValidationError(
            f"grouped cache missing cache_manifest.json: {cache.cache_dir}"
        )

    cache.load = broken_load
    cfg = SimpleNamespace(cache_ready_timeout_s=30.0)

    with pytest.raises(DecodedCacheValidationError, match="cache_manifest"):
        RollingShardedDataset._load_after_ready(cache, cfg)
    assert cache.load_calls == 1
