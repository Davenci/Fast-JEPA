"""按数据集删除磁盘解码缓存：路径安全校验 + 回收空间统计。

``rolling_cache`` 里**唯一**主动删文件的模块（其余模块只写自己的缓存目录）。删除目标由
:mod:`rolling_cache.cache_index` 解析，本模块只负责安全地执行：

* 只删 ``<root>/`` 之内、且已被识别为缓存目录的目录（``resolve`` 后逐条校验，防 ``..``/
  软链跑到根外）；
* 正在构建（``build_state.json`` 为 building 且无 READY）的目录默认跳过，``force=True``
  才删；
* 删完后用 ``rmdir`` 收掉**空**的「数据集层目录」，不递归删它（里面可能还有别的组的缓存）。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .cache_index import CacheEntry
from .geometry import _dir_size


@dataclass
class CleanupReport:
    """删除结果：删掉的、跳过的（附原因）、回收字节数与清掉的空数据集层目录。"""

    removed: list[CacheEntry] = field(default_factory=list)
    skipped: list[tuple[CacheEntry, str]] = field(default_factory=list)
    freed_bytes: int = 0
    removed_dataset_dirs: list[Path] = field(default_factory=list)

    @property
    def removed_count(self) -> int:
        return len(self.removed)


def _is_inside(path: Path, root: Path) -> bool:
    """``path`` 是否严格位于 ``root`` 之内（两者都取 resolve 后的真实路径）。"""
    resolved = path.resolve(strict=False)
    resolved_root = root.resolve(strict=False)
    if resolved == resolved_root:
        return False
    return resolved_root in resolved.parents


def delete_cache_entries(
    entries: list[CacheEntry],
    *,
    root: str | Path,
    force: bool = False,
    dry_run: bool = False,
) -> CleanupReport:
    """删除给定缓存目录；``dry_run=True`` 只统计不落删。

    返回 :class:`CleanupReport`（``skipped`` 里的原因可直接展示给用户）。同一数据集层目录
    下若无剩余内容，目录本身也会被删掉。
    """
    root_path = Path(root).expanduser()
    report = CleanupReport()
    for entry in entries:
        if not _is_inside(entry.path, root_path):
            report.skipped.append((entry, f"不在缓存根目录内: {entry.path}"))
            continue
        if not entry.path.is_dir():
            report.skipped.append((entry, "目录已不存在"))
            continue
        if entry.building and not force:
            report.skipped.append((entry, "正在构建（build_state=building），加 --force 才删"))
            continue
        size = _dir_size(entry.path)
        if dry_run:
            report.removed.append(entry)
            report.freed_bytes += size
            continue
        shutil.rmtree(entry.path)
        report.removed.append(entry)
        report.freed_bytes += size

    if not dry_run:
        report.removed_dataset_dirs = _prune_empty_dirs(
            [entry.path for entry in report.removed], root_path
        )
    return report


def _prune_empty_dirs(removed_paths: list[Path], root_path: Path) -> list[Path]:
    """自下而上收掉被删空的父目录（``<数据集指纹>/{combos,groups}`` 及其本身）。

    只用 ``rmdir``（非空必失败并停止向上），因此不会碰到还有内容的目录，也不会删到 ``root``
    本身。返回被收掉的目录（自下而上）。
    """
    pruned: list[Path] = []
    for path in removed_paths:
        current = Path(path).parent
        while current != root_path and _is_inside(current, root_path):
            try:
                current.rmdir()
            except OSError:
                break
            pruned.append(current)
            current = current.parent
    return pruned
