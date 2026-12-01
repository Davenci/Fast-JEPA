"""磁盘解码缓存的读侧：``DiskDecodedCacheReader`` 与 ``MergedCacheReader``。

只负责读取已构建的分片缓存（memmap 打开/切分/LRU）与多字段组合并视图，不参与构建。
构建侧见 ``builder.py``；容量报告见 ``capacity.py``。均通过 ``disk_cache.py`` 再导出，
保持旧的 ``from rolling_cache.disk_cache import ...`` 路径不变。
"""

from __future__ import annotations

import bisect
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from rolling_cache.geometry import (
    DecodedCacheError,
    DecodedCacheSchemaError,
    DecodedCacheValidationError,
    SHARD_LAYOUT_STRICT,
    field_frame_bytes,
    shard_file_name,
    _json_read,
)


class DiskDecodedCacheReader:
    """只读分片缓存，带进程内 LRU 的已打开 memmap 缓存。"""

    def __init__(self, cache_dir: Path, open_shard_cache_size: int):
        self.cache_dir = Path(cache_dir)
        self.manifest = _json_read(self.cache_dir / "manifest.json")
        self.open_shard_cache_size = max(1, int(open_shard_cache_size))
        self.field_specs = self.manifest["fields"]
        self.shard_ranges = self.manifest["shard_ranges"]
        self._shard_ends = tuple(end for _, end in self.shard_ranges)
        self.num_frames = int(self.manifest["num_frames"])
        self._open_shards: OrderedDict[int, dict[str, np.memmap]] = OrderedDict()
        self._open_shards_lock = threading.Lock()

    @classmethod
    def from_cache(cls, cache_dir: Path, open_shard_cache_size: int) -> "DiskDecodedCacheReader":
        cache_dir = Path(cache_dir)
        if not (cache_dir / "READY").is_file():
            raise DecodedCacheValidationError(f"Decoded cache is missing READY: {cache_dir}")
        return cls(cache_dir, open_shard_cache_size)

    def validate_schema(self, expected: dict) -> None:
        manifest = self.manifest
        for key in (
            "preprocess_version",
            "dataset_path",
            "num_frames",
            "frames_per_shard",
            "fields",
            "shard_ranges",
        ):
            if key == "fields":
                field_specs_match(manifest.get(key), expected.get(key))
            else:
                if manifest.get(key) != expected.get(key):
                    raise DecodedCacheSchemaError(
                        f"Cache schema mismatch at {key}: "
                        f"{manifest.get(key)!r} != {expected.get(key)!r}"
                    )
        # sample_mapping_digest 为可选键：只有当双方都提供了该键时才校验一致。
        # 一方缺失（旧缓存 / source 返回 None）时按不支持跨配置复用处理（该键不参与）。
        if "sample_mapping_digest" in expected:
            if manifest.get("sample_mapping_digest") != expected["sample_mapping_digest"]:
                raise DecodedCacheSchemaError(
                    "Cache sample-mapping digest mismatch: "
                    f"{manifest.get('sample_mapping_digest')!r} != "
                    f"{expected['sample_mapping_digest']!r}"
                )
        self._validate_all_shard_files(require_all=True)

    def _field_dir(self, key: str) -> Path:
        return self.cache_dir / key.replace("/", "_")

    def _expected_shard_bytes(self, shard_id: int, key: str) -> int:
        start, end = self.shard_ranges[shard_id]
        return field_frame_bytes(self.field_specs[key]) * (end - start)

    def _validate_all_shard_files(self, require_all: bool) -> None:
        missing = []
        invalid = []
        tmp_files = []
        for shard_id in range(len(self.shard_ranges)):
            for key in self.field_specs:
                path = self._field_dir(key) / shard_file_name(shard_id)
                tmp_path = path.with_suffix(".dat.tmp")
                if tmp_path.exists():
                    tmp_files.append(str(tmp_path))
                if not path.exists():
                    missing.append(str(path))
                    continue
                if path.stat().st_size != self._expected_shard_bytes(shard_id, key):
                    invalid.append(str(path))
        if invalid:
            raise DecodedCacheValidationError(
                "Decoded cache shard size mismatch: " + ", ".join(invalid)
            )
        if require_all and missing:
            raise DecodedCacheValidationError(
                "Decoded cache is missing shards: " + ", ".join(missing)
            )
        if require_all and tmp_files:
            raise DecodedCacheValidationError(
                "Decoded cache contains unfinished temporary shards: " + ", ".join(tmp_files)
            )

    def validate_complete(self) -> None:
        self._validate_all_shard_files(require_all=True)

    def _open_shard(self, shard_id: int) -> dict[str, np.memmap]:
        with self._open_shards_lock:
            if shard_id in self._open_shards:
                self._open_shards.move_to_end(shard_id)
                return self._open_shards[shard_id]

            start, end = self.shard_ranges[shard_id]
            shard = {}
            for key, spec in self.field_specs.items():
                path = self._field_dir(key) / shard_file_name(shard_id)
                shape = (end - start, *tuple(spec["frame_shape"]))
                shard[key] = np.memmap(
                    path, dtype=np.dtype(spec["dtype"]), mode="r", shape=shape
                )
            self._open_shards[shard_id] = shard
            self._open_shards.move_to_end(shard_id)
            while len(self._open_shards) > self.open_shard_cache_size:
                self._open_shards.popitem(last=False)
            return shard

    def locate_shard(self, idx: int) -> int:
        """返回包含全局帧 ``idx`` 的物理分片 id。"""
        if idx < 0 or idx >= self.num_frames:
            raise IndexError(f"Decoded cache index out of range: {idx}")
        shard_id = bisect.bisect_right(self._shard_ends, idx)
        if shard_id >= len(self.shard_ranges):
            raise IndexError(f"Unable to locate shard for cache index {idx}")
        return shard_id

    def read_range(self, start_idx: int, end_idx: int) -> dict[str, np.ndarray]:
        """拷贝一个连续的 ``[start_idx, end_idx)`` 帧区间。

        该区间不得跨越物理分片。:func:`plan_strict_windows` 产生的窗口总是满足此约束。
        """
        if start_idx < 0 or end_idx > self.num_frames or start_idx >= end_idx:
            raise IndexError(
                f"Invalid decoded-cache range [{start_idx}, {end_idx}) for "
                f"num_frames={self.num_frames}"
            )
        shard_id = self.locate_shard(start_idx)
        shard_start, shard_end = self.shard_ranges[shard_id]
        if end_idx - 1 >= shard_end:
            raise DecodedCacheError(
                f"Decoded-cache range [{start_idx}, {end_idx}) crosses shard {shard_id} "
                f"boundary [{shard_start}, {shard_end})"
            )
        local_start = start_idx - shard_start
        local_end = end_idx - shard_start
        shard = self._open_shard(shard_id)
        return {
            key: np.ascontiguousarray(array[local_start:local_end])
            for key, array in shard.items()
        }

    def copy_range_to(
        self,
        start_idx: int,
        end_idx: int,
        destinations: dict[str, np.ndarray],
        destination_offset: int = 0,
    ) -> None:
        """把一个连续的源区间拷贝进预分配的滚动池数组。

        ``destinations`` 必须包含每个缓存的字段，且每个 destination 在末尾维度上
        必须具备源帧的 shape/dtype。
        """
        if start_idx < 0 or end_idx > self.num_frames or start_idx >= end_idx:
            raise IndexError(
                f"Invalid decoded-cache range [{start_idx}, {end_idx}) for "
                f"num_frames={self.num_frames}"
            )
        if destination_offset < 0:
            raise DecodedCacheError("destination_offset must be non-negative")

        shard_id = self.locate_shard(start_idx)
        shard_start, shard_end = self.shard_ranges[shard_id]
        if end_idx - 1 >= shard_end:
            raise DecodedCacheError(
                f"Decoded-cache range [{start_idx}, {end_idx}) crosses shard {shard_id} "
                f"boundary [{shard_start}, {shard_end})"
            )
        local_start = start_idx - shard_start
        local_end = end_idx - shard_start
        shard = self._open_shard(shard_id)
        for key, array in shard.items():
            if key not in destinations:
                raise DecodedCacheError(f"Missing destination field {key!r}")
            destination = destinations[key]
            destination[destination_offset : destination_offset + (end_idx - start_idx)] = array[
                local_start:local_end
            ]

    def get_item(self, idx: int) -> dict[str, np.ndarray]:
        """返回一帧原始解码结果（按字段返回 numpy 数组）。"""
        if idx < 0 or idx >= self.num_frames:
            raise IndexError(f"Decoded cache index out of range: {idx}")
        shard_id = bisect.bisect_right(self._shard_ends, idx)
        if shard_id >= len(self.shard_ranges):
            raise IndexError(f"Unable to locate shard for cache index {idx}")
        start, _ = self.shard_ranges[shard_id]
        local_idx = idx - start
        shard = self._open_shard(shard_id)
        return {
            key: np.ascontiguousarray(array[local_idx]).copy()
            for key, array in shard.items()
        }


class MergedCacheReader:
    """把多个字段组的 ``DiskDecodedCacheReader`` 聚合为完整字段视图。

    对外暴露与 ``DiskDecodedCacheReader`` 相同的最小接口，滚动池因此不感知字段组。

    不变量：所有底层 reader 的 ``num_frames`` / ``frames_per_shard`` /
    ``shard_ranges`` / ``sample_mapping_digest`` 必须完全一致，否则拒绝加载
    （字段组只允许独立的磁盘构建与生命周期，不允许不同的样本行数或几何）。
    """

    def __init__(self, readers: dict[str, DiskDecodedCacheReader]):
        if not readers:
            raise DecodedCacheValidationError("MergedCacheReader requires at least one reader")
        self._readers = dict(readers)
        self._validate_common()

        # 合并字段 schema（字段名必须全局唯一）。
        self.field_specs: dict[str, dict] = {}
        for reader in readers.values():
            for key, spec in reader.field_specs.items():
                if key in self.field_specs:
                    raise DecodedCacheSchemaError(
                        f"duplicate field across groups: {key!r}"
                    )
                self.field_specs[key] = spec

        first = next(iter(readers.values()))
        self.num_frames = first.num_frames
        self.shard_ranges = first.shard_ranges
        self._shard_ends = first._shard_ends
        # 透传缓存目录（rolling 层用它推导 /dev/shm 命名空间与 shard_layout）。
        self.cache_dir = first.cache_dir
        self._shard_layout = first.manifest.get("shard_layout", SHARD_LAYOUT_STRICT)

    def _validate_common(self) -> None:
        first = next(iter(self._readers.values()))
        first_fps = first.manifest.get("frames_per_shard")
        for name, reader in self._readers.items():
            if reader.num_frames != first.num_frames:
                raise DecodedCacheSchemaError(
                    f"group {name!r} num_frames mismatch: "
                    f"{reader.num_frames} != {first.num_frames}"
                )
            if reader.manifest.get("frames_per_shard") != first_fps:
                raise DecodedCacheSchemaError(
                    f"group {name!r} frames_per_shard mismatch: "
                    f"{reader.manifest.get('frames_per_shard')!r} != {first_fps!r}"
                )
            if reader.shard_ranges != first.shard_ranges:
                raise DecodedCacheSchemaError(
                    f"group {name!r} shard_ranges mismatch"
                )
            # 不再要求各组的 sample_mapping_digest 相同：字段组模式下每组用自己的
            # 组级内容摘要（field_content_digest），不同组摘要本就不同。跨组样本映射
            # 一致性改由组合层（cache_manifest.json 里的全局 sample_mapping_digest）校验。

    @property
    def manifest(self) -> dict:
        """返回组合级 manifest 视图（字段为所有组并集）。"""
        return {
            "preprocess_version": next(iter(self._readers.values())).manifest.get(
                "preprocess_version"
            ),
            "dataset_path": next(iter(self._readers.values())).manifest.get("dataset_path"),
            "num_frames": self.num_frames,
            "frames_per_shard": next(iter(self._readers.values())).manifest.get(
                "frames_per_shard"
            ),
            "shard_layout": self._shard_layout,
            "fields": self.field_specs,
            "shard_ranges": self.shard_ranges,
            "sample_mapping_digest": next(iter(self._readers.values())).manifest.get(
                "sample_mapping_digest"
            ),
        }

    def _reader_for(self, key: str) -> DiskDecodedCacheReader:
        for reader in self._readers.values():
            if key in reader.field_specs:
                return reader
        raise KeyError(f"field {key!r} not found in any group")

    def get_item(self, idx: int) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for reader in self._readers.values():
            out.update(reader.get_item(idx))
        return out

    def read_range(self, start_idx: int, end_idx: int) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for reader in self._readers.values():
            out.update(reader.read_range(start_idx, end_idx))
        return out

    def copy_range_to(
        self,
        start_idx: int,
        end_idx: int,
        destinations: dict[str, np.ndarray],
        destination_offset: int = 0,
    ) -> None:
        # 把 destinations 按「所属字段组」分组：每个组 reader 的 copy_range_to 会遍历
        # 该组 shard 的**全部**字段并要求这些字段都能在传入的 destinations 里找到，
        # 因此必须一次性传入该组所有字段的 destination（不能逐字段只传一个，否则会因
        # 组内其余字段（如 future_state / __global_step__）缺失而报 Missing destination field）。
        per_group: dict[int, dict[str, np.ndarray]] = {}
        for key, dest in destinations.items():
            reader = self._reader_for(key)
            per_group.setdefault(id(reader), {})[key] = dest
        for reader in self._readers.values():
            group_dests = per_group.get(id(reader))
            if group_dests:
                reader.copy_range_to(
                    start_idx,
                    end_idx,
                    group_dests,
                    destination_offset,
                )

    def validate_complete(self) -> None:
        for reader in self._readers.values():
            reader.validate_complete()

    def validate_schema(self, expected: dict) -> None:
        """按组合字段并集校验 schema。"""
        field_specs_match(self.field_specs, expected.get("fields", {}))


def field_specs_match(actual: dict, expected: dict) -> None:
    if set(actual) != set(expected):
        raise DecodedCacheSchemaError(
            "Cached fields differ from requested fields: "
            f"cache={sorted(actual)}, requested={sorted(expected)}"
        )
    for key, actual_spec in actual.items():
        expected_spec = expected[key]
        if actual_spec["frame_shape"] != expected_spec["frame_shape"]:
            raise DecodedCacheSchemaError(
                f"Cache field shape mismatch for {key}: "
                f"{actual_spec['frame_shape']} != {expected_spec['frame_shape']}"
            )
        if actual_spec.get("dtype") != expected_spec.get("dtype"):
            raise DecodedCacheSchemaError(
                f"Cache field dtype mismatch for {key}: "
                f"{actual_spec.get('dtype')} != {expected_spec.get('dtype')}"
            )


__all__ = ["DiskDecodedCacheReader", "MergedCacheReader", "field_specs_match"]
