"""缓存目录索引：把 ``<root>/<数据集指纹>/...`` 反查成「哪个数据集」（只读）。

目录层级（见 ``docs/机制说明.md`` 与 ``sample_source.py``）：

* ``<root>/<数据集指纹>``：指纹 = ``cache_fingerprint(dataset_path)``，**不可逆**；
* ``<root>/<指纹>/combos/<组合指纹>/cache_manifest.json``：组合缓存，只记指纹、映射摘要、
  ``num_frames`` 与组声明，**不含数据集路径**；
* ``<root>/<指纹>/groups/<组指纹>/manifest.json``：组缓存，spec 里落了 ``dataset_path``；
* ``<root>/<指纹>/<配置指纹>/manifest.json``：单组缓存，spec 里同样有 ``dataset_path``。

所以组合缓存要顺着 ``groups[].digest`` **两跳**才能读出数据集。本模块把这段反查做成纯读
API，供 ``cache_cli`` 的「列出」与「按数据集删除」共用；不产生任何副作用。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .geometry import _dir_size, _json_read, cache_fingerprint

MANIFEST = "manifest.json"
COMBO_MANIFEST = "cache_manifest.json"
BUILD_STATE = "build_state.json"
COMBO_DIR = "combos"
GROUP_DIR = "groups"
KINDS = ("combo", "single", "group")


def _read_json(path: Path) -> dict:
    """读 JSON；文件缺失或损坏时返回 ``{}``（索引必须容忍半成品 / 手工改坏的目录）。"""
    try:
        payload = _json_read(path)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


@dataclass
class CacheEntry:
    """一个缓存目录（组合 / 单组 / 组）的可读身份。"""

    kind: str  # combo | single | group
    path: Path
    dataset_fingerprint: str = ""
    dataset_path: str | None = None
    num_frames: int | None = None
    sample_mapping_digest: str | None = None
    fields: list[str] = field(default_factory=list)
    groups: dict[str, str] = field(default_factory=dict)
    frames_per_shard: int | None = None
    global_step_owner: str | None = None
    ready: bool = False
    building: bool = False
    size_bytes: int | None = None
    # 缓存目录**自身**的 st_mtime（epoch 秒）。构建时不断创建文件 ⇒ ≈ 构建完成时间，
    # 供 GC 的 --older-than 判定；注意它不随目录内已有文件的修改而更新。
    mtime: float | None = None

    @property
    def dataset_missing(self) -> bool:
        """数据集目录是否已不在本机（缓存必为可清理的孤儿）。"""
        return bool(self.dataset_path) and not Path(self.dataset_path).exists()

    def to_dict(self, root: Path) -> dict:
        return {
            "kind": self.kind,
            "path": str(self.path),
            "relative_path": str(self.path.relative_to(root)),
            "dataset_fingerprint": self.dataset_fingerprint,
            "dataset_path": self.dataset_path,
            "dataset_missing": self.dataset_missing,
            "num_frames": self.num_frames,
            "sample_mapping_digest": self.sample_mapping_digest,
            "fields": self.fields,
            "groups": self.groups,
            "frames_per_shard": self.frames_per_shard,
            "global_step_owner": self.global_step_owner,
            "ready": self.ready,
            "building": self.building,
            "size_bytes": self.size_bytes,
            "mtime": self.mtime,
        }


def _dir_mtime(cache_dir: Path) -> float | None:
    """缓存目录自身的 ``st_mtime``；目录已消失/不可读时返回 ``None``（不抛）。"""
    try:
        return cache_dir.stat().st_mtime
    except OSError:
        return None


def _is_building(cache_dir: Path, ready: bool) -> bool:
    """是否正在构建（``build_state.json`` 为 building 且尚无 READY）——删除时要避开。"""
    if ready:
        return False
    state = _read_json(cache_dir / BUILD_STATE)
    return state.get("state") == "building"


def _entry(
    kind: str,
    cache_dir: Path,
    dataset_fingerprint: str,
    manifest: dict,
    *,
    dataset_path: str | None,
    groups: dict[str, str] | None = None,
    fields: list[str] | None = None,
    sizes: bool,
) -> CacheEntry:
    ready = (cache_dir / "READY").is_file()
    return CacheEntry(
        kind=kind,
        path=cache_dir,
        dataset_fingerprint=dataset_fingerprint,
        dataset_path=dataset_path,
        num_frames=manifest.get("num_frames"),
        sample_mapping_digest=manifest.get("sample_mapping_digest"),
        fields=sorted(fields if fields is not None else (manifest.get("fields") or {})),
        groups=groups or {},
        frames_per_shard=manifest.get("frames_per_shard"),
        global_step_owner=manifest.get("global_step_owner"),
        ready=ready,
        building=_is_building(cache_dir, ready),
        size_bytes=_dir_size(cache_dir) if sizes else None,
        mtime=_dir_mtime(cache_dir),
    )


def _group_dataset_path(dataset_dir: Path, group_digest: str) -> str | None:
    manifest = _read_json(dataset_dir / GROUP_DIR / group_digest / MANIFEST)
    path = manifest.get("dataset_path")
    return str(path) if path else None


def _scan_combo(dataset_dir: Path, combo_dir: Path, fingerprint: str, sizes: bool) -> CacheEntry:
    manifest = _read_json(combo_dir / COMBO_MANIFEST)
    declared = {
        name: str(spec.get("digest"))
        for name, spec in (manifest.get("groups") or {}).items()
        if isinstance(spec, dict) and spec.get("digest")
    }
    # 两跳反查：任一组的 manifest 都带同一 dataset_path。
    dataset_path = next(
        (
            found
            for digest in declared.values()
            if (found := _group_dataset_path(dataset_dir, digest))
        ),
        None,
    )
    fields = [
        name
        for spec in (manifest.get("groups") or {}).values()
        if isinstance(spec, dict)
        for name in (spec.get("fields") or [])
        if name != "__global_step__"
    ]
    return _entry(
        "combo",
        combo_dir,
        fingerprint,
        manifest,
        dataset_path=dataset_path,
        groups=declared,
        fields=set(fields),
        sizes=sizes,
    )


def _scan_manifest_dir(kind: str, cache_dir: Path, fingerprint: str, sizes: bool) -> CacheEntry:
    manifest = _read_json(cache_dir / MANIFEST)
    fields = [name for name in (manifest.get("fields") or {}) if name != "__global_step__"]
    return _entry(
        kind,
        cache_dir,
        fingerprint,
        manifest,
        dataset_path=manifest.get("dataset_path") or None,
        fields=fields,
        sizes=sizes,
    )


def scan_cache_root(root: str | Path, *, sizes: bool = False) -> list[CacheEntry]:
    """扫描缓存根目录，返回所有「数据集层」下的组合 / 单组 / 组缓存条目。

    ``root`` 不存在或不是目录时抛 ``NotADirectoryError``；``sizes=True`` 会额外统计各目录
    占用（大缓存根会慢）。
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"缓存根目录不存在或不是目录: {root}")
    entries: list[CacheEntry] = []
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        fingerprint = dataset_dir.name
        combos_dir = dataset_dir / COMBO_DIR
        if combos_dir.is_dir():
            for combo_dir in sorted(p for p in combos_dir.iterdir() if p.is_dir()):
                if (combo_dir / COMBO_MANIFEST).is_file():
                    entries.append(_scan_combo(dataset_dir, combo_dir, fingerprint, sizes))
        groups_dir = dataset_dir / GROUP_DIR
        if groups_dir.is_dir():
            for group_dir in sorted(p for p in groups_dir.iterdir() if p.is_dir()):
                if (group_dir / MANIFEST).is_file():
                    entries.append(_scan_manifest_dir("group", group_dir, fingerprint, sizes))
        for single_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            if single_dir.name in (COMBO_DIR, GROUP_DIR):
                continue
            if (single_dir / MANIFEST).is_file():
                entries.append(
                    _scan_manifest_dir("single", single_dir, fingerprint, sizes)
                )
    return entries


def group_by_dataset(entries: list[CacheEntry]) -> dict[str | None, list[CacheEntry]]:
    """按数据集路径分组（读不到路径的归到 ``None``，即半成品/已损坏的目录）。"""
    grouped: dict[str | None, list[CacheEntry]] = {}
    for entry in entries:
        grouped.setdefault(entry.dataset_path, []).append(entry)
    return grouped


def _same_path(left: str | Path, right: str | Path) -> bool:
    return Path(left).expanduser().resolve(strict=False) == Path(right).expanduser().resolve(
        strict=False
    )


def select_entries(
    entries: list[CacheEntry],
    *,
    dataset_path: str | Path | None = None,
    kinds: tuple[str, ...] = KINDS,
    fingerprint: str | None = None,
    paths: Sequence[str | Path] | None = None,
) -> list[CacheEntry]:
    """按数据集路径、缓存种类、数据集指纹、目录路径筛选（删除目标集合就是这么定的）。

    各条件之间是**与**关系。``fingerprint`` 按数据集层目录名匹配，因此**也能选中解析不出
    ``dataset_path`` 的半成品**（是 ``dataset_path`` 筛选的超集）；``paths`` 只在**已扫描到的
    条目**里匹配（调用方传进来的路径无法凭空构造删除目标，删不到 root 之外的东西）。
    """
    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown:
        raise ValueError(f"未知缓存种类: {unknown}，可选 {list(KINDS)}")
    selected = [entry for entry in entries if entry.kind in kinds]
    if dataset_path is not None:
        selected = [
            entry
            for entry in selected
            if entry.dataset_path and _same_path(entry.dataset_path, dataset_path)
        ]
    if fingerprint is not None:
        selected = [
            entry for entry in selected if entry.dataset_fingerprint == fingerprint
        ]
    if paths is not None:
        wanted = list(paths)
        selected = [
            entry
            for entry in selected
            if any(_same_path(entry.path, path) for path in wanted)
        ]
    return selected


def dataset_dir_for_root(root: str | Path, dataset_path: str | Path) -> Path:
    """某数据集在缓存根下的「数据集层目录」（``<root>/<cache_fingerprint(数据集路径)>``）。"""
    return Path(root).expanduser() / cache_fingerprint(dataset_path)
