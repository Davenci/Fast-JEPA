"""``rolling-cache`` 命令行：查看与删除磁盘解码缓存目录。

缓存目录名是哈希（``<root>/<cache_fingerprint(dataset_path)>/...``），光看目录认不出数据集；
本工具用 :mod:`rolling_cache.cache_index` 两跳反查出 ``dataset_path``，再按数据集列出或删除。

用法::

    # 列出：哈希目录 → 哪个数据集、步数、映射摘要、字段组、占用
    python -m rolling_cache.cache_cli list --root /path/to/rolling_cache --sizes

    # 只看某个数据集；机器可读
    python -m rolling_cache.cache_cli list --root /path/to/rolling_cache --dataset /data/ds --json

    # 精确到单个缓存目录（--path 只在已扫描到的条目里匹配，删不出 root）
    python -m rolling_cache.cache_cli delete --root /path/to/rolling_cache --path <缓存目录> --dry-run

    # 预览要删什么（不落删）
    python -m rolling_cache.cache_cli delete --root /path/to/rolling_cache --dataset /data/ds --dry-run

    # 真删（必须显式 --yes；只删该数据集名下的缓存目录）
    python -m rolling_cache.cache_cli delete --root /path/to/rolling_cache --dataset /data/ds --yes

安装后也可直接用 ``rolling-cache list ...``（``[project.scripts]`` 入口）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cache_index import (
    KINDS,
    CacheEntry,
    group_by_dataset,
    scan_cache_root,
    select_entries,
)
from .cleanup import delete_cache_entries
from .geometry import human_bytes


def _short_digest(digest: str | None) -> str:
    return digest[:8] if digest else "-"


def _entry_line(entry: CacheEntry, *, sizes: bool) -> str:
    flags = []
    if not entry.ready:
        flags.append("构建中" if entry.building else "无 READY（半成品）")
    if entry.dataset_missing:
        flags.append("数据已不在本机")
    line = (
        f"  [{entry.kind:6s}] {entry.path.name}"
        f"  步数={entry.num_frames if entry.num_frames is not None else '-'}"
        f"  映射摘要={_short_digest(entry.sample_mapping_digest)}"
        f"  字段={','.join(entry.fields) if entry.fields else '-'}"
    )
    if sizes:
        line += f"  占用={human_bytes(entry.size_bytes or 0)}"
    if flags:
        line += f"  [{ ' / '.join(flags)}]"
    return line


def _print_report(entries: list[CacheEntry], root: Path, *, sizes: bool) -> None:
    if not entries:
        print(f"{root}: 没有匹配的缓存目录")
        return
    for dataset_path, group in sorted(
        group_by_dataset(entries).items(), key=lambda item: str(item[0])
    ):
        fingerprint = group[0].dataset_fingerprint
        print(f"\n数据集: {dataset_path or '<未解析到 dataset_path>（半成品 / 已损坏）'}")
        print(f"  数据集层目录（哈希）: {fingerprint}")
        for entry in sorted(group, key=lambda e: (e.kind, -(e.num_frames or 0))):
            print(_entry_line(entry, sizes=sizes))
            if entry.groups:
                print(
                    "           组: "
                    + ", ".join(
                        f"{name}({_short_digest(digest)})"
                        for name, digest in sorted(entry.groups.items())
                    )
                )
    if sizes:
        print(f"\n合计 {len(entries)} 个缓存目录，{human_bytes(sum(e.size_bytes or 0 for e in entries))}")


def _cmd_list(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser()
    entries = scan_cache_root(root, sizes=args.sizes)
    entries = select_entries(
        entries,
        dataset_path=args.dataset,
        kinds=tuple(args.kind),
        fingerprint=args.fingerprint,
        paths=args.path,
    )
    if args.json:
        print(json.dumps([e.to_dict(root.resolve(strict=False)) for e in entries], ensure_ascii=False, indent=2))
        return 0
    print(f"缓存根目录: {root.resolve(strict=False)}")
    _print_report(entries, root, sizes=args.sizes)
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser()
    entries = scan_cache_root(root, sizes=False)
    targets = select_entries(
        entries,
        dataset_path=args.dataset,
        kinds=tuple(args.kind),
        fingerprint=args.fingerprint,
        paths=args.path,
    )
    if not targets:
        print(f"没有匹配的缓存目录（数据集={args.dataset}，种类={list(args.kind)}）")
        return 1
    planned = sum(
        1 for entry in targets if not entry.building or args.force
    )
    dry_run = args.dry_run or not args.yes
    if not args.yes and not args.dry_run:
        print("将要删除以下缓存目录（加 --yes 真正执行，或 --dry-run 只看计划）：")
    report = delete_cache_entries(targets, root=root, force=args.force, dry_run=dry_run)
    for entry in report.removed:
        print(f"  {'将删除' if dry_run else '已删除'} [{entry.kind}] {entry.path}")
    for entry, reason in report.skipped:
        print(f"  跳过 [{entry.kind}] {entry.path}：{reason}")
    verb = "可回收" if dry_run else "已回收"
    print(
        f"\n{verb} {human_bytes(report.freed_bytes)}，"
        f"{report.removed_count}/{len(targets)} 个目录"
        + (f"（计划内可删 {planned} 个）" if dry_run else "")
    )
    if report.removed_dataset_dirs:
        print("清理空目录: " + ", ".join(str(p) for p in report.removed_dataset_dirs))
    if dry_run and not args.yes:
        print("（未加 --yes，本次没有真正删除）")
    return 0


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", required=True, help="rolling_cache 根目录（lerobot_cache_root）")
    parser.add_argument("--dataset", default=None, help="数据集根目录（真实路径）")
    parser.add_argument(
        "--kind",
        action="append",
        choices=KINDS,
        default=None,
        help=f"缓存种类，可重复；默认全部 {list(KINDS)}",
    )
    parser.add_argument(
        "--fingerprint", default=None, help="数据集层指纹（哈希目录名），用于精确定位一层"
    )
    parser.add_argument(
        "--path",
        action="append",
        default=None,
        help="缓存目录路径，可重复；**只在已扫描到的条目里匹配**，不会删到未扫描的路径",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rolling-cache", description="查看 / 删除 rolling_cache 磁盘解码缓存目录"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="列出缓存目录及其对应数据集")
    _add_common(list_parser)
    list_parser.add_argument("--sizes", action="store_true", help="统计各目录占用（大缓存根会慢）")
    list_parser.add_argument("--json", action="store_true", help="输出 JSON")
    list_parser.set_defaults(func=_cmd_list)

    delete_parser = subparsers.add_parser("delete", help="删除指定数据集的缓存目录")
    _add_common(delete_parser)
    delete_parser.add_argument("--yes", action="store_true", help="确认执行（缺省只打印计划）")
    delete_parser.add_argument("--dry-run", action="store_true", help="只打印计划，不删")
    delete_parser.add_argument(
        "--force", action="store_true", help="连「正在构建」的目录也删（默认跳过）"
    )
    delete_parser.set_defaults(func=_cmd_delete)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.kind is None:
        args.kind = list(KINDS)
    if args.dataset is not None:
        args.dataset = str(Path(args.dataset).expanduser().resolve(strict=False))
    try:
        return args.func(args)
    except NotADirectoryError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
