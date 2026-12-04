"""规划 / 几何 / 辅助函数单元测试。

覆盖位于 ``rolling_cache.geometry``（历史上在 ``disk_cache``）的纯函数：
shard/window/pool 规划、几何校验、字节统计、缓存指纹，以及人性化字节辅助。

这些测试锁定*当前*行为，为模块拆分提供回归安全网。
"""

from pathlib import Path

import numpy as np
import pytest

from rolling_cache.geometry import (
    DecodedCacheConfigurationError,
    ROLLING_NUM_LOADERS,
    ROLLING_POOL_SIZE,
    ROLLING_WINDOW_SIZE,
    cache_fingerprint,
    field_frame_bytes,
    human_bytes,
    plan_rolling_pools,
    plan_strict_shard_ranges,
    plan_strict_windows,
    shard_expected_bytes,
    shard_file_name,
    suggest_rolling_geometry,
    total_cache_bytes,
    validate_rolling_geometry,
)


# ---------------------------------------------------------------- shard 分片


@pytest.mark.parametrize(
    ("num_frames", "frames_per_shard", "expected"),
    [
        (600, 100, [[0, 100], [100, 200], [200, 300], [300, 400], [400, 500], [500, 600]]),
        (250, 100, [[0, 100], [100, 200], [200, 250]]),
        (100, 100, [[0, 100]]),                     # 恰一个 shard
        (101, 100, [[0, 100], [100, 101]]),         # 尾 shard 只有 1 帧
        (0, 100, []),                               # 空数据集
        (1, 100, [[0, 1]]),                         # 单帧
    ],
)
def test_plan_strict_shard_ranges_param(num_frames, frames_per_shard, expected):
    assert plan_strict_shard_ranges(num_frames, frames_per_shard) == expected


@pytest.mark.parametrize("frames_per_shard", [0, -1])
def test_plan_strict_shard_ranges_invalid_shard_size(frames_per_shard):
    with pytest.raises(DecodedCacheConfigurationError):
        plan_strict_shard_ranges(num_frames=100, frames_per_shard=frames_per_shard)


# ---------------------------------------------------------------- windows 窗口


@pytest.mark.parametrize(
    ("num_frames", "frames_per_shard", "window_size", "expected_lengths"),
    [
        (200, 100, 40, [40, 40, 20, 40, 40, 20]),   # 跨 2 shard，每 shard 尾部变短
        (100, 100, 50, [50, 50]),                   # 单 shard 恰好整除
        (100, 100, 100, [100]),                     # window == shard
        (100, 100, 30, [30, 30, 30, 10]),           # 单 shard 尾窗口变短
    ],
)
def test_plan_strict_windows_param(num_frames, frames_per_shard, window_size, expected_lengths):
    ranges = plan_strict_shard_ranges(num_frames, frames_per_shard)
    windows = plan_strict_windows(ranges, window_size=window_size)
    assert [w["length"] for w in windows] == expected_lengths
    # 每个窗口的全局跨度必须落在单个 shard 内（不跨 shard）
    for w in windows:
        shard_id = w["shard_id"]
        lo, hi = ranges[shard_id]
        assert lo <= w["global_start"] < w["global_end"] <= hi


@pytest.mark.parametrize("window_size", [0, -1])
def test_plan_strict_windows_invalid_window_size(window_size):
    with pytest.raises(DecodedCacheConfigurationError):
        plan_strict_windows([[0, 100]], window_size=window_size)


# ---------------------------------------------------------------- pools 池


@pytest.mark.parametrize(
    ("num_windows", "num_loaders", "expected_sizes"),
    [
        (10, 4, [4, 4, 2]),     # 常规分组，最后一组不足
        (8, 4, [4, 4]),         # 恰好整除
        (3, 4, [3]),            # 不足一个完整 loader
        (1, 4, [1]),            # 单窗口
        (0, 4, []),             # 空窗口列表
        (10, 10, [10]),         # num_loaders == 窗口数
    ],
)
def test_plan_rolling_pools_param(num_windows, num_loaders, expected_sizes):
    windows = [{"window_id": i} for i in range(num_windows)]
    pools = plan_rolling_pools(windows, num_loaders=num_loaders)
    assert [len(p) for p in pools] == expected_sizes


@pytest.mark.parametrize("num_loaders", [0, -1])
def test_plan_rolling_pools_invalid_loaders(num_loaders):
    with pytest.raises(DecodedCacheConfigurationError):
        plan_rolling_pools([{"window_id": 0}], num_loaders=num_loaders)


# ---------------------------------------------------------------- validation 校验


@pytest.mark.parametrize(
    ("frames_per_shard", "batch_size", "world_size", "window_size", "num_loaders"),
    [
        (32768, 512, 4, 4096, 16),   # 默认几何
        (4096, 8, 1, 4096, 16),      # window == shard
        (8192, 4, 2, 4096, 16),      # 多卡
        (2000, 100, 1, 500, 16),     # 整除
    ],
)
def test_validate_rolling_geometry_ok_param(
    frames_per_shard, batch_size, world_size, window_size, num_loaders
):
    validate_rolling_geometry(
        frames_per_shard, batch_size=batch_size, world_size=world_size,
        window_size=window_size, num_loaders=num_loaders,
    )


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        (dict(frames_per_shard=1000, batch_size=64, world_size=1, window_size=64), "shard 非 window 整数倍"),
        (dict(frames_per_shard=6, batch_size=4, world_size=1, window_size=3, num_loaders=2), "pool 非 effective batch 整数倍"),
        (dict(frames_per_shard=4096, batch_size=4096, world_size=1, window_size=4096), "window_size 未大于 batch_size"),
        (dict(frames_per_shard=4096, batch_size=64, world_size=1, window_size=8192), "window_size 超过 frames_per_shard"),
        (dict(frames_per_shard=-1, batch_size=64, world_size=1, window_size=4096), "frames_per_shard 非正"),
        (dict(frames_per_shard=4096, batch_size=0, world_size=1, window_size=4096), "batch_size 非正"),
        (dict(frames_per_shard=4096, batch_size=64, world_size=0, window_size=4096), "world_size 非正"),
    ],
)
def test_validate_rolling_geometry_invalid_param(kwargs, reason):
    with pytest.raises(DecodedCacheConfigurationError):
        validate_rolling_geometry(**kwargs)


# ---------------------------------------------------------------- byte accounting 字节统计


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({"frame_shape": [480, 640, 3], "dtype": "uint8"}, 480 * 640 * 3),
        ({"frame_shape": [8], "dtype": "float32"}, 8 * 4),
        ({"frame_shape": [1], "dtype": "int64"}, 1 * 8),
        ({"frame_shape": [2, 2, 2], "dtype": "uint8"}, 2 * 2 * 2),
    ],
)
def test_field_frame_bytes_param(spec, expected):
    assert field_frame_bytes(spec) == expected


def test_total_and_shard_bytes():
    specs = {
        "video": {"frame_shape": [2, 2, 3], "dtype": "uint8"},
        "state": {"frame_shape": [4], "dtype": "float32"},
    }
    per_step = (2 * 2 * 3) + (4 * 4)  # 12 + 16 = 28
    assert total_cache_bytes(specs, num_frames=100) == per_step * 100
    assert shard_expected_bytes(specs, 0, 10) == {
        "video": (2 * 2 * 3) * 10,
        "state": (4 * 4) * 10,
    }


# ---------------------------------------------------------------- 小型辅助


@pytest.mark.parametrize(
    ("shard_id", "expected"),
    [
        (0, "shard-000000.dat"),
        (7, "shard-000007.dat"),
        (123456, "shard-123456.dat"),
    ],
)
def test_shard_file_name_padding(shard_id, expected):
    assert shard_file_name(shard_id) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "0.00B"),
        (512, "512.00B"),
        (1024, "1.00KiB"),
        (1024 * 1024, "1.00MiB"),
        (1024 * 1024 * 1024, "1.00GiB"),
        (1024 * 1024 * 1024 * 1024, "1.00TiB"),
    ],
)
def test_human_bytes(value, expected):
    assert human_bytes(value) == expected


def test_cache_fingerprint_stable_and_resolved():
    a = cache_fingerprint("/tmp/foo/../foo")
    b = cache_fingerprint("/tmp/foo")
    assert a == b  # 先 resolve 再 hash
    assert len(a) == 16


# ---------------------------------------------------------------- suggest 自动推导

_BF = 3 * 921600  # 3 个 480x640x3 uint8 相机 ≈ 每帧 2.76MB
_SHM_100G = 100 * 1024**3


def _assert_valid(geometry: dict, batch_size: int, world_size: int):
    """推导结果必须通过 validate_rolling_geometry 且满足 shm 上界。"""
    r = geometry
    validate_rolling_geometry(
        r["frames_per_shard"], batch_size, world_size,
        window_size=r["window_size"], num_loaders=r["num_loaders"],
    )
    # shm 占用不超过可用 × 0.8（safety_factor 默认 0.8）
    assert r["shm_used_bytes"] <= _SHM_100G * 0.8


@pytest.mark.parametrize("batch_size,world_size", [(64, 4), (32, 8), (1, 1), (128, 1), (7, 3)])
def test_suggest_returns_valid_geometry(batch_size, world_size):
    r = suggest_rolling_geometry(
        batch_size, world_size, bytes_per_frame=_BF, shm_available_bytes=_SHM_100G
    )
    _assert_valid(r, batch_size, world_size)
    assert r["window_size"] > batch_size
    assert r["num_loaders"] >= 1
    assert r["frames_per_shard"] % r["window_size"] == 0


def test_suggest_doc_example_matches():
    """文档算例：window=4096, num_loaders=3, frames_per_shard=32768。"""
    r = suggest_rolling_geometry(64, 4, bytes_per_frame=_BF, shm_available_bytes=_SHM_100G)
    assert r["window_size"] == 4096
    assert r["num_loaders"] == 3
    assert r["frames_per_shard"] == 32768


def test_suggest_respects_targets():
    r = suggest_rolling_geometry(
        64, 4, bytes_per_frame=_BF, shm_available_bytes=_SHM_100G,
        target_window=8192, target_num_loaders=16,
    )
    # target_window 会被对齐到有效 batch(256) 的倍数，这里 8192 已是倍数。
    assert r["window_size"] == 8192
    # target_num_loaders 受 shm 上界约束，16 会超所以被下调。
    assert 1 <= r["num_loaders"] < 16
    _assert_valid(r, 64, 4)


@pytest.mark.parametrize("bad_field", ["bytes_per_frame", "shm_available_bytes"])
def test_suggest_rejects_non_positive(bad_field):
    kwargs = dict(
        batch_size=64, world_size=4,
        bytes_per_frame=_BF, shm_available_bytes=_SHM_100G,
    )
    kwargs[bad_field] = 0
    with pytest.raises(DecodedCacheConfigurationError):
        suggest_rolling_geometry(**kwargs)


def test_suggest_raises_when_shm_too_small():
    with pytest.raises(DecodedCacheConfigurationError):
        suggest_rolling_geometry(64, 4, bytes_per_frame=_BF, shm_available_bytes=1 * 1024**2)


def test_suggest_shm_usage_ratio_consistent():
    r = suggest_rolling_geometry(64, 4, bytes_per_frame=_BF, shm_available_bytes=_SHM_100G)
    assert abs(r["shm_usage_ratio"] - r["shm_used_bytes"] / _SHM_100G) < 1e-9
    assert r["pool_capacity"] == r["num_loaders"] * r["window_size"]
    assert r["pool_bytes"] == _BF * r["pool_capacity"]


@pytest.mark.parametrize("fixed_fps", [8192, 16384, 32768])
def test_suggest_respects_fixed_frames_per_shard(fixed_fps):
    """构建缓存时已定 frames_per_shard：建议必须恒等于它，不得被推导/裹挟改变。"""
    r = suggest_rolling_geometry(
        64, 4, bytes_per_frame=_BF, shm_available_bytes=_SHM_100G,
        target_window=4096, target_num_loaders=8, frames_per_shard=fixed_fps,
    )
    assert r["frames_per_shard"] == fixed_fps
    # window_size 须 ≤ frames_per_shard 且整除它（约束①）。
    assert r["window_size"] <= fixed_fps
    assert fixed_fps % r["window_size"] == 0
    _assert_valid(r, 64, 4)


@pytest.mark.parametrize("fixed_fps", [4096, 8192])
def test_suggest_fixed_frames_per_shard_use_full_shm(fixed_fps):
    """use_full_shm 模式下，frames_per_shard 仍是固定约束，不被顶成 window_size。"""
    r = suggest_rolling_geometry(
        64, 4, bytes_per_frame=_BF, shm_available_bytes=_SHM_100G,
        target_window=4096, target_num_loaders=8, frames_per_shard=fixed_fps,
        target_shm_usage_ratio=0.8,
    )
    # 关键回归：之前 use_full_shm 会把 frames_per_shard 强制改成 window_size。
    assert r["frames_per_shard"] == fixed_fps
    assert r["window_size"] <= fixed_fps
    _assert_valid(r, 64, 4)


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("usage_ratio", [None, 0.8])
def test_suggest_small_fixed_shard_across_ranks(world_size, usage_ratio):
    available_bytes = 96 * 1024**3
    geometry = suggest_rolling_geometry(
        256, world_size, bytes_per_frame=300296,
        shm_available_bytes=available_bytes, frames_per_shard=512,
        target_window=512, target_num_loaders=8,
        target_shm_usage_ratio=usage_ratio,
    )
    validate_rolling_geometry(
        512, 256, world_size, window_size=geometry["window_size"],
        num_loaders=geometry["num_loaders"],
    )
    assert geometry["frames_per_shard"] == 512
    assert geometry["window_size"] == 512
    assert geometry["pool_capacity"] % (256 * world_size) == 0
    assert geometry["shm_used_bytes"] <= available_bytes * 0.8


def test_suggest_fixed_shard_aligns_loader_count_to_global_batch():
    geometry = suggest_rolling_geometry(
        256, 4, bytes_per_frame=300296,
        shm_available_bytes=96 * 1024**3, frames_per_shard=512,
        target_window=512, target_num_loaders=3,
    )
    assert geometry["window_size"] == 512
    assert 0 < geometry["num_loaders"] <= 3
    assert geometry["num_loaders"] % 2 == 0
    validate_rolling_geometry(
        512, 256, 4, window_size=geometry["window_size"],
        num_loaders=geometry["num_loaders"],
    )


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("usage_ratio", [None, 0.8])
def test_suggest_rejects_shm_below_minimum_global_pool(world_size, usage_ratio):
    minimum_pool_bytes = 300296 * (256 * world_size) * 2
    with pytest.raises(DecodedCacheConfigurationError):
        suggest_rolling_geometry(
            256, world_size, bytes_per_frame=300296,
            shm_available_bytes=minimum_pool_bytes - 1,
            frames_per_shard=512, target_window=512, target_num_loaders=8,
            target_shm_usage_ratio=usage_ratio,
        )


def test_suggest_fixed_shard_chooses_window_that_fits_loader_limit():
    geometry = suggest_rolling_geometry(
        256, 4, bytes_per_frame=300296,
        shm_available_bytes=96 * 1024**3, frames_per_shard=1024,
        target_window=512, target_num_loaders=1,
    )
    assert geometry["window_size"] == 1024
    assert geometry["num_loaders"] == 1
    validate_rolling_geometry(
        1024, 256, 4, window_size=geometry["window_size"],
        num_loaders=geometry["num_loaders"],
    )
