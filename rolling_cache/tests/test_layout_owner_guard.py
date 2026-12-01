"""回归：等待 layout 时必须能区分「有 owner 在建」与「永远不会有人建」。

背景（线上事故 2026-09-16）：多卡训练里各 rank 是独立进程、各自 compose 配置，
而 ``logdir`` 含 ``${now:%H-%M-%S}``，跨进程可能差 1 秒。旧实现拿 logdir 派生
``/dev/shm/agn_rolling_cache/<hash>``，于是 rank0 与 rank1 落到不同目录：rank0 在
自己目录建好 ``layout.json``，rank1 在另一个空目录里 ``_wait_for_layout`` 死等，
一路耗满 ``wait_timeout_s``（默认 7200s = 2 小时）才抛
``Timed out waiting for rolling pool layout``，把一次配置错误伪装成"训练卡住"。

修复后 ``_wait_for_layout`` 在宽限期后检查本 run 目录是否真被 owner 持有
（``.run.lock`` 被 flock 占住）：无人认领就立即失败并给出可执行的排查提示。
本文件锁定该行为，防止回退成"空等 2 小时"。
"""

import fcntl
import time
from pathlib import Path

import pytest

from rolling_cache import layout
from rolling_cache.errors import RollingStateError
from rolling_cache.layout import LayoutMixin


class _FakeLayout(LayoutMixin):
    """只驱动 ``_wait_for_layout`` 所需的最小状态。"""

    def __init__(self, base: Path, root: Path, timeout: float) -> None:
        self._base_shm_root = base
        self._shm_root = root
        self.wait_timeout_s = float(timeout)


def _make_dirs(tmp_path: Path) -> tuple[Path, Path]:
    base = tmp_path / "runhash"
    root = base / "schema"
    root.mkdir(parents=True)
    return base, root


class _VirtualClock:
    """把 ``rolling_cache.layout`` 看到的时间换成虚拟时钟：``sleep`` 只推进读数，不真的等。

    本文件两个用例原本靠真等 30s（宽限期）与 40s（owner 写出 layout）来构造时序，
    占整个 rolling_cache 测试集约 95% 的时间。换虚拟时钟后语义不变（poll 循环、flock
    判定、宽限期公式走的都是真实代码路径），70s 压到毫秒级；而且虚拟读数可以**直接断言**
    「确实等满了宽限期」，比原来的真实计时更精确。
    """

    def __init__(self, on_advance=None) -> None:
        self.now = 0.0
        self._on_advance = on_advance

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += float(seconds)
        if self._on_advance is not None:
            self._on_advance(self.now)


def test_unowned_layout_fails_fast(tmp_path, monkeypatch):
    """没有任何 owner 时，必须远早于 wait_timeout_s 失败，且报错可指导排查。"""
    base, root = _make_dirs(tmp_path)
    # 给一个很大的超时：若实现退化成纯轮询，虚拟读数会一路涨到 7200s。
    fake = _FakeLayout(base, root, timeout=7200.0)
    clock = _VirtualClock()
    monkeypatch.setattr(layout, "time", clock)

    started = time.monotonic()
    with pytest.raises(RollingStateError) as excinfo:
        fake._wait_for_layout()
    elapsed = time.monotonic() - started

    # 宽限期是 min(30, max(5, timeout*0.05))，这里为 30s：虚拟读数证明它正好在宽限期后放弃
    # （而不是耗满 7200s），真实耗时证明没有真等。
    assert 29.0 <= clock.now <= 31.0, f"应在宽限期(30s)后放弃，虚拟读数={clock.now:.2f}s"
    assert elapsed < 5.0, f"不应真等，实际耗时 {elapsed:.2f}s"
    message = str(excinfo.value)
    # 报错必须点明「无人初始化」与「各 rank shm_root 分叉」这一最可能原因。
    assert "No rolling-cache owner" in message
    assert "shm_root" in message
    assert "${now:...}" in message


def test_owner_holding_lock_is_not_rejected(tmp_path, monkeypatch):
    """有 owner 持有 .run.lock 且稍后写出 layout 时，不得误判为无人认领。

    宽限期（30s）故意设得比 layout 出现时间（虚拟时间 31s）短，确保"只凭超时"不会误杀。
    """
    base, root = _make_dirs(tmp_path)
    lock_file = open(base / ".run.lock", "w")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

    def _owner_writes_after_grace(now: float) -> None:
        # 虚拟时间越过宽限期之后才写出 layout —— 与旧版「owner 真等 40s 后才写出」同义。
        if now >= 31.0 and not (root / "layout.json").exists():
            (root / "layout.json").write_text("{}", encoding="utf-8")

    clock = _VirtualClock(on_advance=_owner_writes_after_grace)
    monkeypatch.setattr(layout, "time", clock)
    try:
        fake = _FakeLayout(base, root, timeout=200.0)
        fake._wait_for_layout()  # 不应抛异常
        assert (root / "layout.json").is_file()
        assert clock.now >= 31.0, "必须撑过宽限期、等到 layout 出现"
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


def test_has_claimed_owner_reflects_lock_state(tmp_path):
    """``_has_claimed_owner`` 直接反映 .run.lock 的持有状态。"""
    base, root = _make_dirs(tmp_path)
    fake = _FakeLayout(base, root, timeout=60.0)

    # 锁文件尚不存在 -> 无 owner。
    assert fake._has_claimed_owner() is False

    # 自己持有 -> 仍然是"无他人持有"。注意 _has_claimed_owner 会先尝试抢锁，
    # 抢到即说明当前没有别的进程在跑初始化。
    lock_file = open(base / ".run.lock", "w")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
    try:
        assert fake._has_claimed_owner() is True
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()

    assert fake._has_claimed_owner() is False
