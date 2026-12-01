"""``cache_index`` 测试：缓存目录 → 数据集的反查（纯读，不碰真实数据）。

覆盖两条解析路径（组合缓存的 ``groups[].digest`` 两跳、单组/组缓存的自带 ``dataset_path``）、
半成品目录（组 manifest 缺失 ⇒ 数据集未知）、以及按数据集/种类筛选。
"""

from __future__ import annotations

import json

import pytest
from rolling_cache.cache_index import (
    CacheEntry,
    dataset_dir_for_root,
    group_by_dataset,
    scan_cache_root,
    select_entries,
)
from rolling_cache.geometry import cache_fingerprint


def _write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_root(tmp_path):
    """组合 + 组 + 单组 + 破损组合 四种缓存目录。"""
    fp = tmp_path / cache_fingerprint("/data/retail_store")
    _write_json(
        fp / "groups" / "5076da3d773fb9cc" / "manifest.json",
        {
            "dataset_path": "/data/retail_store",
            "num_frames": 84,
            "sample_mapping_digest": "ea87353adbbf849d",
            "fields": {"state": {}, "future_state": {}, "__global_step__": {}},
        },
    )
    (fp / "groups" / "5076da3d773fb9cc" / "READY").write_text("84\n", encoding="utf-8")
    _write_json(
        fp / "combos" / "643dff653f765859" / "cache_manifest.json",
        {
            "num_frames": 84,
            "sample_mapping_digest": "ea87353adbbf849d",
            "frames_per_shard": 16,
            "global_step_owner": "state",
            "groups": {
                "state": {
                    "digest": "5076da3d773fb9cc",
                    "fields": ["state", "future_state", "__global_step__"],
                },
            },
        },
    )
    (fp / "combos" / "643dff653f765859" / "READY").write_text("84\n", encoding="utf-8")
    _write_json(
        fp / "abcdef0123456789" / "manifest.json",
        {"dataset_path": "/data/other", "num_frames": 20750, "fields": {"state": {}}},
    )
    # 组 manifest 缺失的组合：读不到 dataset_path
    broken = tmp_path / "deadbeef00000000" / "combos" / "aaaabbbbccccdddd"
    _write_json(
        broken / "cache_manifest.json",
        {"num_frames": 10, "groups": {"state": {"digest": "1111222233334444", "fields": ["state"]}}},
    )
    return tmp_path


def test_combo_dataset_path_resolved_through_group_manifest(tmp_path):
    entries = {e.path.name: e for e in scan_cache_root(_make_root(tmp_path))}
    combo = entries["643dff653f765859"]
    assert combo.kind == "combo"
    assert combo.dataset_path == "/data/retail_store"
    assert combo.dataset_fingerprint == cache_fingerprint("/data/retail_store")
    assert combo.num_frames == 84
    assert combo.ready is True and combo.building is False
    assert combo.groups == {"state": "5076da3d773fb9cc"}
    assert combo.fields == ["future_state", "state"]  # __global_step__ 不是字段
    assert combo.frames_per_shard == 16 and combo.global_step_owner == "state"


def test_single_group_and_unknown_dataset_are_distinguished(tmp_path):
    entries = {e.path.name: e for e in scan_cache_root(_make_root(tmp_path))}
    assert entries["abcdef0123456789"].kind == "single"
    assert entries["abcdef0123456789"].dataset_path == "/data/other"
    assert entries["5076da3d773fb9cc"].kind == "group"

    broken = entries["aaaabbbbccccdddd"]
    assert broken.dataset_path is None
    assert broken.ready is False and broken.building is False
    assert list(group_by_dataset([broken])) == [None]


def test_select_entries_filters_by_dataset_and_kind(tmp_path):
    entries = scan_cache_root(_make_root(tmp_path))
    retail = select_entries(entries, dataset_path="/data/retail_store")
    assert {e.kind for e in retail} == {"combo", "group"}
    assert select_entries(entries, dataset_path="/data/retail_store", kinds=("combo",)) == [
        e for e in retail if e.kind == "combo"
    ]
    # 路径写成带 .. 的等价形式也能匹配（两侧都 resolve）
    assert len(select_entries(entries, dataset_path="/data/../data/retail_store")) == 2
    assert select_entries(entries, dataset_path="/data/nope") == []
    with pytest.raises(ValueError, match="未知缓存种类"):
        select_entries(entries, kinds=("video",))


def test_select_entries_filters_by_fingerprint_and_path(tmp_path):
    entries = scan_cache_root(_make_root(tmp_path))
    fingerprint = cache_fingerprint("/data/retail_store")
    by_fp = select_entries(entries, fingerprint=fingerprint)
    assert by_fp and all(e.dataset_fingerprint == fingerprint for e in by_fp)
    # 指纹按目录名匹配 ⇒ 覆盖「解析不出 dataset_path」的半成品，是 dataset_path 筛选的超集
    by_ds = select_entries(entries, dataset_path="/data/retail_store")
    assert by_ds and all(e in by_fp for e in by_ds)
    # 指纹按「目录名」匹配（物理定位），数据集路径按 manifest 声明匹配（逻辑归属）：
    # 同一指纹层下手工放错/拷进来的 other 数据集缓存只会被指纹选中。
    extra = [e for e in by_fp if id(e) not in {id(x) for x in by_ds}]
    assert {e.dataset_path for e in extra} == {"/data/other"}
    # 精确到单条目：只选路径命中的那些，顺序跟随扫描结果
    combo = next(e for e in entries if e.kind == "combo")
    assert select_entries(entries, paths=[combo.path]) == [combo]
    wanted = [combo, entries[0]]
    assert select_entries(entries, paths=[e.path for e in wanted]) == [
        e for e in entries if e in wanted
    ]
    # 传进来的路径必须已扫描到：root 外的路径不会成为删除目标
    assert select_entries(entries, paths=[tmp_path / "not_in_root"]) == []
    assert select_entries(entries, fingerprint="0" * 16) == []
    # 与其它条件是与关系
    assert select_entries(entries, fingerprint=fingerprint, kinds=("combo",)) == [
        e for e in by_fp if e.kind == "combo"
    ]


def test_every_entry_carries_mtime(tmp_path):
    entries = scan_cache_root(_make_root(tmp_path))
    assert entries
    for entry in entries:
        assert entry.mtime is not None and entry.mtime > 0
        assert entry.to_dict(tmp_path)["mtime"] == entry.mtime


def test_dataset_dir_for_root_matches_layout(tmp_path):
    assert dataset_dir_for_root(tmp_path, "/data/retail_store") == (
        tmp_path / cache_fingerprint("/data/retail_store")
    )


def test_scan_cache_root_rejects_non_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        scan_cache_root(tmp_path / "not_there")


def test_missing_dataset_path_is_flagged(tmp_path):
    entry: CacheEntry = next(
        e for e in scan_cache_root(_make_root(tmp_path)) if e.path.name == "5076da3d773fb9cc"
    )
    assert entry.dataset_missing is True  # /data/retail_store 不存在
    payload = entry.to_dict(tmp_path)
    assert payload["dataset_missing"] is True
    assert payload["relative_path"].startswith(cache_fingerprint("/data/retail_store") + "/groups/")


def test_top_level_package_lazy_import_without_torch():
    import rolling_cache

    # 顶层包应能成功访问不需要 torch 的成员与属性
    assert hasattr(rolling_cache, "CacheEntry")
    assert hasattr(rolling_cache, "RollingShardedDataset")
    assert "RollingShardedDataset" in dir(rolling_cache)
