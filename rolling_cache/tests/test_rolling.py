"""滚动规划冒烟测试（原先在 rolling_cache.__main__）。

把原先由 `python -m rolling_cache.rolling_cache` 执行的纯规划行为，
固化为正式的 pytest，包括 ROLLING_POOL_SIZE 的导入回归。
"""

from rolling_cache.disk_cache import plan_strict_shard_ranges
from rolling_cache.geometry import (
    ROLLING_NUM_LOADERS,
    ROLLING_POOL_SIZE,
    ROLLING_WINDOW_SIZE,
    plan_rolling_pools,
    plan_strict_windows,
    validate_rolling_geometry,
)


def test_rolling_planner_smoke():
    num_frames = 209_560
    fps = 32_768
    validate_rolling_geometry(fps, batch_size=512, world_size=4)
    ranges = plan_strict_shard_ranges(num_frames, fps)
    windows = plan_strict_windows(ranges, ROLLING_WINDOW_SIZE)
    pools = plan_rolling_pools(windows, ROLLING_NUM_LOADERS)

    assert len(ranges) == 7
    assert ranges[0] == [0, 32768]
    assert ranges[-1] == [196608, 209560]
    assert windows[-1]["length"] == 12952 % ROLLING_WINDOW_SIZE
    assert pools[-1][-1]["length"] == 12952 % ROLLING_WINDOW_SIZE

    full_pool_valid = sum(w["length"] for w in pools[0])
    # 这断言 ROLLING_POOL_SIZE 可导入且正确（针对此前缺 import 的 NameError 的回归）。
    assert full_pool_valid == ROLLING_POOL_SIZE
    assert full_pool_valid % (512 * 4) == 0


def test_rolling_pool_size_constant():
    assert ROLLING_POOL_SIZE == ROLLING_NUM_LOADERS * ROLLING_WINDOW_SIZE == 16 * 4096
