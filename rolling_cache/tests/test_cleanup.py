"""``cleanup`` 测试：按数据集删除缓存目录的安全边界。

重点锁三件事：只删缓存根之内的目录、正在构建的目录默认跳过（``force`` 才删）、删空后
``<数据集指纹>/{combos,groups}`` 及其自身都被收掉。
"""

from __future__ import annotations

import json

from rolling_cache.cache_index import CacheEntry, scan_cache_root
from rolling_cache.cleanup import delete_cache_entries


def _write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_cache(root, fingerprint: str, digest: str, *, ready: bool = True) -> CacheEntry:
    """造一个最小可识别的组缓存目录，并返回它的索引条目。"""
    cache_dir = root / fingerprint / "groups" / digest
    _write_json(
        cache_dir / "manifest.json",
        {"dataset_path": "/data/ds", "num_frames": 10, "fields": {"state": {}}},
    )
    (cache_dir / "shard-000000.dat").write_bytes(b"x" * 32)
    if ready:
        (cache_dir / "READY").write_text("10\n", encoding="utf-8")
    return next(e for e in scan_cache_root(root) if e.path == cache_dir)


def test_delete_removes_cache_and_prunes_empty_dataset_dirs(tmp_path):
    entry = _make_cache(tmp_path, "fp00000000000000", "digest0000000000")
    report = delete_cache_entries([entry], root=tmp_path)

    assert report.removed_count == 1
    assert report.freed_bytes > 0
    assert not entry.path.exists()
    assert not (tmp_path / "fp00000000000000").exists()  # groups/ 与数据集层目录都被收掉
    assert [p.name for p in report.removed_dataset_dirs] == ["groups", "fp00000000000000"]


def test_delete_keeps_other_caches_in_same_dataset_dir(tmp_path):
    keep = _make_cache(tmp_path, "fp00000000000000", "keep000000000000")
    drop = _make_cache(tmp_path, "fp00000000000000", "drop000000000000")

    report = delete_cache_entries([drop], root=tmp_path)
    assert report.removed_count == 1
    assert keep.path.is_dir() and (keep.path / "READY").is_file()
    assert (tmp_path / "fp00000000000000" / "groups").is_dir()


def test_delete_refuses_paths_outside_root(tmp_path):
    outside = tmp_path / "outside" / "groups" / "digest0000000000"
    _write_json(
        outside / "manifest.json",
        {"dataset_path": "/data/ds", "num_frames": 10, "fields": {"state": {}}},
    )
    root = tmp_path / "cache_root"
    root.mkdir()
    entry = CacheEntry(kind="group", path=outside, dataset_fingerprint="whatever")

    report = delete_cache_entries([entry], root=root)
    assert report.removed_count == 0
    assert outside.is_dir()  # 根目录之外一律不动
    assert "不在缓存根目录内" in report.skipped[0][1]


def test_delete_skips_building_dir_unless_forced(tmp_path):
    entry = _make_cache(tmp_path, "fp00000000000000", "digest0000000000", ready=False)
    _write_json(entry.path / "build_state.json", {"spec": {}, "state": "building"})
    building = next(e for e in scan_cache_root(tmp_path) if e.path == entry.path)
    assert building.building is True

    report = delete_cache_entries([building], root=tmp_path)
    assert report.removed_count == 0 and entry.path.is_dir()
    assert "正在构建" in report.skipped[0][1]

    forced = delete_cache_entries([building], root=tmp_path, force=True)
    assert forced.removed_count == 1 and not entry.path.exists()


def test_dry_run_only_reports(tmp_path):
    entry = _make_cache(tmp_path, "fp00000000000000", "digest0000000000")
    report = delete_cache_entries([entry], root=tmp_path, dry_run=True)
    assert report.removed_count == 1 and report.freed_bytes > 0
    assert entry.path.is_dir()  # 没落删
    assert (tmp_path / "fp00000000000000").is_dir()


def test_delete_missing_dir_is_skipped(tmp_path):
    entry = _make_cache(tmp_path, "fp00000000000000", "digest0000000000")
    entry.path.rename(entry.path.parent / "moved")
    report = delete_cache_entries([entry], root=tmp_path)
    assert report.removed_count == 0
    assert report.skipped[0][1] == "目录已不存在"
