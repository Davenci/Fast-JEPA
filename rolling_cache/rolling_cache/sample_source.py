"""SampleSource 抽象 + 通用的逐步样本缓存。

本模块是解码缓存子系统的*可复用*接缝。滚动池（``rolling_cache.py``）工作在一个
自包含训练样本的扁平序列上；本模块定义了「一个样本如何产生、如何映射回其来源」
的契约，因此磁盘缓存与滚动池都不需要了解任何具体数据集。

项目通过为自己的数据集实现 :class:`SampleSource` 并交给 :class:`StepSampleCache`
来接入子系统。其余一切 —— 分片规划、磁盘持久化、并发构建、/dev/shm 滚动池、
ack 协议 —— 都原样复用。

.. code-block:: python

    class MySource(SampleSource):
        @property
        def num_steps(self) -> int: ...                # 有效训练步总数
        def decode_step(self, global_step: int) -> dict[str, np.ndarray]: ...
        def episode_of(self, global_step: int) -> tuple[int, int]: ...   # (episode, 步内偏移)
"""

from __future__ import annotations

import abc
import hashlib
import json
import logging
from pathlib import Path
from typing import Callable, Collection

import numpy as np

from rolling_cache.disk_cache import (
    DiskDecodedCacheBuilder,
    DiskDecodedCacheReader,
    MergedCacheReader,
)
from rolling_cache.geometry import (
    DEFAULT_BUILD_WORKERS,
    DEFAULT_CAPACITY_SAFETY_FACTOR,
    DEFAULT_FRAMES_PER_SHARD,
    DEFAULT_OPEN_SHARD_CACHE_SIZE,
    DEFAULT_WRITE_CONCURRENCY,
    PREPROCESS_VERSION,
    DecodedCacheConfigurationError,
    DecodedCacheSchemaError,
    DecodedCacheValidationError,
    cache_fingerprint,
    field_frame_bytes,
    _json_read,
    _json_write,
)

log = logging.getLogger(__name__)


class SampleSource(abc.ABC):
    """以全局步为索引的自包含训练样本生产者。

    一个「样本」是一个 ``dict[str, np.ndarray]``，其中每个条目都必须对一个
    训练步完全自包含（一旦 slot 被覆写，滚动池无法再从相邻样本重新推导出它）。
    它必须包含一个保留的 ``__global_step__`` int64 ``[1]`` 条目，用于在消费时
    把 slot 映射回其来源（例如用于变长语言的重读）。
    """

    @property
    @abc.abstractmethod
    def num_steps(self) -> int:
        """有效训练步总数（== 缓存条目数）。"""

    @abc.abstractmethod
    def decode_step(
        self,
        global_step: int,
        *,
        fields: Collection[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """在 ``global_step`` 处解码一个样本（不含 ``__global_step__``）。

        - ``fields=None``：返回完整样本（保持原有语义）。
        - ``fields`` 非空：只需返回请求的字段，**不得为生成无关字段而解码视频**；
          这是字段级复用的前提（构建 state 组时不触碰视频）。

        缓存层会自行追加 ``__global_step__``；实现只需返回领域字段
        （例如 ``video.*``、``state.*``、``action.*``）。
        """

    @abc.abstractmethod
    def episode_of(self, global_step: int) -> tuple[int, int]:
        """把 ``global_step`` 映射回 ``(episode_index, in_episode_step)``。"""

    @abc.abstractmethod
    def field_specs(self) -> dict[str, dict]:
        """返回 ``{field_name: {"frame_shape": [...], "dtype": "..."}}``。

        shape 必须与该字段在 ``decode_step`` 中返回的一致。
        """

    def sample_mapping_digest(self) -> str | None:
        """返回「全局步 → 源数据位置」映射的稳定摘要，供缓存复用安全校验。

        该摘要必须覆盖一切影响 ``global_step`` 到具体样本（episode/frame）映射的
        参数：episode 列表与顺序、episode 长度、样本筛选（如 ``max_episodes``）、
        ``action_horizon`` 等影响有效步数的项。

        约定：

        - 返回一个**稳定字符串**（对相同数据与映射输出一致）时，缓存层会把它纳入
          身份校验，跨配置复用 shared 组前用它判断映射是否一致；
        - 返回 ``None`` 表示该 source **无法生成可靠摘要**，此时不得跨配置复用，
          只能退化为完整样本单组缓存。默认实现返回 ``None``。

        返回随机值或忽略关键映射参数都会导致错误复用，属于实现错误。
        """
        return None

    def field_content_digest(self, fields: Collection[str]) -> str | None:
        """返回**仅基于给定字段集合**的稳定内容摘要（组级），供字段组复用判断。

        与 :meth:`sample_mapping_digest`（**全局**映射摘要）不同，本方法只反映
        ``fields`` 所覆盖字段的源内容（如只 stat 这些字段对应的视频 / data 文件）。
        这样字段组可按**本组字段**单独算指纹，新增一路相机（新增一个组）不会令
        其它视频组的指纹变化。

        约定：

        - 返回**稳定字符串**时，字段组的组指纹用它替代全局 ``mapping_digest``；
        - 返回 ``None`` 表示不支持组级摘要，字段组回退用全局 ``mapping_digest``
          （此时新增相机可能令所有组指纹变化）。

        默认返回 ``None``。
        """
        return None

    def get_dataset_statistics(self) -> dict:
        """可选的数据集统计信息（例如用于保存 ``dataset_statistics.json``）。

        暴露逐数据集统计信息的子类可重写此方法。默认返回空 dict，因此调用方
        可以无条件调用它。
        """
        return {}


def _parse_field_groups(
    field_groups: dict | None,
    field_specs: dict[str, dict],
    source_config: dict,
) -> dict[str, dict] | None:
    """校验并规范化 ``field_groups`` 声明。

    返回规范化后的分组（组名 -> ``{"fields": [...], "config_keys": [...] | None}``），
    或 ``None`` 表示未声明（单组模式）。

    校验规则（见实施方案 §3.3）：
    - 每个 source 字段必须恰好属于一个组（``__global_step__`` 也按普通字段处理，
      由调用方决定归属；此处仅做归属唯一性校验）；
    - 字段名不得跨组重复；
    - 显式 ``config_keys`` 只允许取 ``source_config`` 中存在的 key，未知 key 报错；
    - 未被任何组声明的 config key 默认报错（避免「漏写依赖 key 后错误复用」）。
    """
    if field_groups is None:
        return None

    declared_fields: set[str] = set()
    normalized: dict[str, dict] = {}
    for group_name, spec in field_groups.items():
        fields = list(spec["fields"])
        config_keys = spec.get("config_keys")
        # 字段归属唯一性
        for f in fields:
            if f in declared_fields:
                raise DecodedCacheConfigurationError(
                    f"field {f!r} appears in multiple field groups"
                )
            declared_fields.add(f)
        # config_keys 校验
        if config_keys is not None:
            unknown = [k for k in config_keys if k not in source_config]
            if unknown:
                raise DecodedCacheConfigurationError(
                    f"field group {group_name!r} declares unknown config_keys: {unknown}"
                )
        normalized[group_name] = {"fields": fields, "config_keys": config_keys}

    # 所有 source 字段（不含保留字段）必须恰好归组；__global_step__ 也须明确。
    all_fields = set(field_specs)
    # __global_step__ 的归属由调用方在分组后处理，这里仅检查非保留字段全覆盖。
    unassigned = all_fields - declared_fields - {"__global_step__"}
    if unassigned:
        raise DecodedCacheConfigurationError(
            f"fields not assigned to any group: {sorted(unassigned)}"
        )

    # 未被任何组声明的 config key 默认报错（runtime_only 未在本期支持）。
    declared_keys: set[str] = set()
    for spec in normalized.values():
        if spec["config_keys"] is None:
            # None 表示使用完整 source_config → 全部 key 都已被隐式声明。
            declared_keys |= set(source_config)
        else:
            declared_keys |= set(spec["config_keys"])
    undeclared = set(source_config) - declared_keys
    if undeclared:
        raise DecodedCacheConfigurationError(
            "source_config keys not declared by any group "
            f"(add to a group's config_keys to declare them): {sorted(undeclared)}"
        )

    return normalized


class StepSampleCache:
    """来自 :class:`SampleSource` 的完整样本通用磁盘缓存。

    字段来自 ``source.field_specs()`` 以及一个保留的 ``__global_step__`` int64
    伴生字段。缓存以「数据集路径 + 配置指纹」为键，因此改变字段集会自动使旧缓存失效。

    传入 ``field_groups`` 时按字段组拆分缓存：每组独立目录与生命周期，消费端通过
    :class:`MergedCacheReader` 获得完整字段视图。
    """

    def __init__(
        self,
        source: SampleSource,
        *,
        dataset_path: str | Path,
        source_config: dict,
        root: str | Path,
        frames_per_shard: int = DEFAULT_FRAMES_PER_SHARD,
        source_factory: Callable[[], SampleSource] | None = None,
        cache_build_workers: int = DEFAULT_BUILD_WORKERS,
        open_shard_cache_size: int = DEFAULT_OPEN_SHARD_CACHE_SIZE,
        capacity_safety_factor: float = DEFAULT_CAPACITY_SAFETY_FACTOR,
        write_concurrency: int = DEFAULT_WRITE_CONCURRENCY,
        field_groups: dict | None = None,
        global_step_owner: str | None = None,
    ):
        self.source = source
        self.dataset_path = str(dataset_path)
        self._root = Path(root)
        self.global_step_owner = global_step_owner
        # 兼容非 SampleSource 的 duck-typing source：未实现 sample_mapping_digest
        # 时视为不支持映射摘要（None），退化为不做跨配置复用的单组语义。
        digest_fn = getattr(source, "sample_mapping_digest", None)
        self.mapping_digest = digest_fn() if callable(digest_fn) else None

        self.field_specs = dict(source.field_specs())
        self.field_specs["__global_step__"] = {"frame_shape": [1], "dtype": "int64"}
        self.num_steps = source.num_steps

        self.field_groups = _parse_field_groups(
            field_groups, self.field_specs, source_config
        )

        fp = cache_fingerprint(self.dataset_path)
        self.dataset_fingerprint = fp

        if self.field_groups is None:
            # 单组：保持原有目录与 builder 语义完全不变。
            dig = self._config_digest(source_config)
            self.cache_dir = Path(root) / fp / dig
            self.builder = DiskDecodedCacheBuilder(
                cache_dir=self.cache_dir,
                cache_root=Path(root),
                field_specs=self.field_specs,
                num_frames=self.num_steps,
                frames_per_shard=frames_per_shard,
                decode_fn=self._decode_fn,
                dataset_path=self.dataset_path,
                source_factory=source_factory,
                open_shard_cache_size=open_shard_cache_size,
                capacity_safety_factor=capacity_safety_factor,
                cache_build_workers=cache_build_workers,
                write_concurrency=write_concurrency,
                sample_mapping_digest=self.mapping_digest,
            )
            self._group_builders: dict[str, DiskDecodedCacheBuilder] | None = None
        else:
            # 分组复用依赖 stable 的「全局步→帧」映射摘要做安全校验；source 无法
            # 生成可靠摘要时禁止分组，退化为完整样本单组缓存（与 API 文档约定一致）。
            if self.mapping_digest is None:
                raise DecodedCacheConfigurationError(
                    "field_groups requires a stable sample_mapping_digest(); "
                    "this source returns None, so field-level reuse is unsafe — "
                    "use a single-group cache instead"
                )
            # 分组：组目录按组指纹全局唯一（可跨 combo 复用），组合目录记录装配。
            combo_digest = self._combo_digest(source_config)
            self._dataset_dir = Path(root) / fp
            self.cache_dir = self._dataset_dir / "combos" / combo_digest
            self.builder = None  # 分组路径不使用单组 builder
            self.source_config = dict(source_config)
            self._group_builders = self._make_group_builders(
                root,
                frames_per_shard,
                source_factory,
                cache_build_workers,
                open_shard_cache_size,
                capacity_safety_factor,
                write_concurrency,
            )

        self._cached_reader: DiskDecodedCacheReader | None = None

    @staticmethod
    def _config_digest(config: dict) -> str:
        s = json.dumps(config, sort_keys=True, default=str)
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    def _group_digest(
        self,
        group_name: str,
        field_specs_subset: dict[str, dict],
        config_values: dict,
        group_fields: list[str],
    ) -> str:
        """组目录指纹：组名 + 字段 schema + 选中配置子集 + 内容摘要 + 预处理版本。

        内容摘要优先用**组级** ``source.field_content_digest(group_fields)``（只反映本组
        字段的源内容，使新增相机不影响其它视频组）；source 不支持时回退全局
        ``mapping_digest``（此时增删相机可能令所有组指纹变化）。必须包含
        ``PREPROCESS_VERSION``，否则版本变化时组目录不变，会命中旧目录并报错。
        """
        content_digest = None
        digest_fn = getattr(self.source, "field_content_digest", None)
        if callable(digest_fn):
            content_digest = digest_fn(group_fields)
        if content_digest is None:
            content_digest = self.mapping_digest
        payload = {
            "group": group_name,
            "preprocess_version": PREPROCESS_VERSION,
            "mapping_digest": content_digest,
            "fields": {
                k: {"frame_shape": v["frame_shape"], "dtype": v["dtype"]}
                for k, v in sorted(field_specs_subset.items())
            },
            "config": config_values,
        }
        s = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    def _group_content_digest(self, group_fields: list[str]) -> str | None:
        """返回某字段组的**内容摘要**，与 ``_group_digest`` 内的逻辑一致。

        优先用 ``source.field_content_digest``（组级，只依赖本组字段源内容）；不支持或
        返回 ``None`` 时回退全局 ``mapping_digest``。供 builder 的 ``sample_mapping_digest``
        使用，确保 make_spec/schema 校验与组指纹一致。
        """
        digest_fn = getattr(self.source, "field_content_digest", None)
        if callable(digest_fn):
            content_digest = digest_fn(group_fields)
            if content_digest is not None:
                return content_digest
        return self.mapping_digest

    def _combo_digest(self, source_config: dict) -> str:
        """组合目录指纹：完整 source_config + 映射摘要 + 组声明 + 预处理版本。

        组合目录是轻量的「装配标记」，随任意配置变化而新建；真正的复用单位是
        组目录（按组指纹全局唯一），共享组跨 combo 复用不依赖本指纹。
        纳入 PREPROCESS_VERSION，确保预处理逻辑升级时 combo 目录也变更。
        """
        parts = sorted(
            f"{name}:{spec['config_keys']}" for name, spec in self.field_groups.items()
        )
        payload = {
            "version": 1,
            "preprocess_version": PREPROCESS_VERSION,
            "mapping_digest": self.mapping_digest,
            "source_config": source_config,
            "groups": parts,
        }
        s = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    def _make_group_builders(
        self,
        root,
        frames_per_shard,
        source_factory,
        cache_build_workers,
        open_shard_cache_size,
        capacity_safety_factor,
        write_concurrency,
    ) -> dict:
        """为每个字段组构造独立的磁盘 builder。

        ``__global_step__`` 默认放入 ``shared`` 组（存在时），否则放入唯一组。
        """
        groups = self.field_groups
        # 确定 __global_step__ 归属。优先级：显式 global_step_owner > 存在 shared 组 >
        # 单组。显式指定时校验该组存在，便于「每路视频独立组」场景把 __global_step__
        # 放入固定组（如 state 组或独立元数据组），任意视频组增删都不影响它。
        owner = self.global_step_owner
        if owner is not None:
            if owner not in groups:
                raise DecodedCacheConfigurationError(
                    f"global_step_owner={owner!r} 不是已声明的字段组：{sorted(groups)}"
                )
        elif "shared" in groups:
            owner = "shared"
        elif len(groups) == 1:
            owner = next(iter(groups))
        else:
            raise DecodedCacheConfigurationError(
                "__global_step__ 未声明归属：field_groups 既无 'shared' 组也非单组，"
                "请通过 global_step_owner 显式指定"
            )

        # 分组 + 多 worker + 无 source_factory 时，分组的 decode_fn 闭包无法被
        # spawn 子进程 pickle；此处强制降级为单 worker（线程路径，闭包可用），
        # 避免在 spawn 时抛晦涩的 pickling 错误。
        if source_factory is None and int(cache_build_workers) > 1:
            log.warning(
                "field groups without source_factory: forcing cache_build_workers=1 "
                "(grouped decode_fn is not picklable across spawn)"
            )
            cache_build_workers = 1

        group_dirs: dict[str, Path] = {}
        builders: dict[str, DiskDecodedCacheBuilder] = {}
        group_digs: dict[str, str] = {}
        for name, spec in groups.items():
            fields = list(spec["fields"])
            if name == owner and "__global_step__" not in fields:
                fields = fields + ["__global_step__"]
            # 该组的字段 schema 子集（含 __global_step__ 当它是 owner 时）。
            fields = [f for f in fields if f in self.field_specs]
            subset = {f: self.field_specs[f] for f in fields}

            # 组目录 = <root>/<dataset指纹>/groups/<组指纹>（全局唯一，跨 combo 复用）
            config_values = self._selected_config(name)
            gdigest = self._group_digest(name, subset, config_values, fields)
            gdir = self._dataset_dir / "groups" / gdigest
            group_dirs[name] = gdir
            group_digs[name] = gdigest

            # 组级内容摘要：与组指纹用同一摘要（field_content_digest），使 builder 的
            # make_spec()/schema 校验与组指纹一致，避免增删相机时组指纹不变但校验报错。
            group_digest = self._group_content_digest(fields)

            decode_fn = self._make_group_decode_fn(fields)
            builders[name] = DiskDecodedCacheBuilder(
                cache_dir=gdir,
                cache_root=self._root,
                field_specs=subset,
                num_frames=self.num_steps,
                frames_per_shard=frames_per_shard,
                decode_fn=decode_fn,
                dataset_path=self.dataset_path,
                source_factory=source_factory,
                open_shard_cache_size=open_shard_cache_size,
                capacity_safety_factor=capacity_safety_factor,
                cache_build_workers=cache_build_workers,
                write_concurrency=write_concurrency,
                sample_mapping_digest=group_digest,
            )

        self._group_dirs = group_dirs
        self._group_digs = group_digs
        self._global_step_owner = owner
        return builders

    def _selected_config(self, group_name: str) -> dict:
        """返回某组声明的配置子集；config_keys=None 时返回完整 source_config。"""
        spec = self.field_groups[group_name]
        keys = spec["config_keys"]
        if keys is None:
            return dict(self.source_config)
        return {k: self.source_config[k] for k in keys}

    def _make_group_decode_fn(self, fields: list[str]):
        """构造只请求指定字段的 decode_fn（``__global_step__`` 由本地回填）。"""
        domain_fields = [f for f in fields if f != "__global_step__"]

        def decode_fn(global_indices: np.ndarray) -> dict[str, np.ndarray]:
            out: dict[str, list] = {f: [] for f in fields}
            for g in global_indices:
                gi = int(g)
                sample = self._decode_one(self.source, gi, domain_fields)
                for f in domain_fields:
                    out[f].append(sample.get(f))
                if "__global_step__" in out:
                    out["__global_step__"].append(np.array([gi], dtype=np.int64))
            return {k: np.stack(v) for k, v in out.items() if v}

        return decode_fn

    # -- 解码回调（DiskDecodedCacheBuilder 的契约）---------------

    def _decode_fn(self, global_indices: np.ndarray) -> dict[str, np.ndarray]:
        """解码一批 step；完整构建时按 fields=None 请求（保持旧语义）。

        字段组细分在阶段 C 由分组后的 decode_fn 注入具体字段集合。
        """
        return self._decode_fields(None, global_indices)

    def _decode_fields(
        self,
        request_fields: list[str] | None,
        global_indices: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """按 ``request_fields`` 解码；``None`` 表示完整样本，``fields`` 参数不被
        source 支持时回退完整解码。"""
        out: dict[str, list] = {k: [] for k in self.field_specs}
        for g in global_indices:
            gi = int(g)
            sample = self._decode_one(self.source, gi, request_fields)
            for k in out:
                if k == "__global_step__":
                    continue
                if k in sample:
                    out[k].append(sample[k])
            out["__global_step__"].append(np.array([gi], dtype=np.int64))
        return {k: np.stack(v) for k, v in out.items() if v}

    @staticmethod
    def _decode_one(source, gi: int, request_fields: list[str] | None) -> dict:
        """调用 source.decode_step；request_fields=None 时不传 fields 参数。"""
        if request_fields is None:
            return source.decode_step(gi)
        try:
            return source.decode_step(gi, fields=request_fields)
        except TypeError as exc:
            # 仅当是「意外的关键字参数 fields」时才回退，避免吞掉真正的解码错误。
            if "fields" not in str(exc):
                raise
            return source.decode_step(gi)

    # -- 公共 API -----------------------------------------------------------

    def build(self):
        if self._group_builders is None:
            if self.builder.is_ready():
                line = f"[rolling_cache] 缓存复用(命中 READY): {self.cache_dir}"
                log.info("%s", line)
                print(line, flush=True)
            else:
                line = f"[rolling_cache] 构建缓存: {self.cache_dir}"
                log.info("%s", line)
                print(line, flush=True)
            return self.builder.build()
        return self._build_grouped()

    def _combo_cache_is_valid(self) -> bool:
        """组合缓存是否已完整且与当前装配一致（可安全复用，无需撤销 READY）。

        non-rank0 的启动路径是「轮询到 READY → load()」，因此只有**确实需要重建**
        组合（组缓存缺失、组合 manifest 不一致）时才允许撤销 READY；否则会与其它
        rank 的 ``load()`` 竞态：它们看到旧 READY 后，READY 已被 rank0 删掉。
        """
        if not (self.cache_dir / "READY").is_file():
            return False
        manifest_path = self.cache_dir / "cache_manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            stored_manifest = _json_read(manifest_path)
        except (OSError, ValueError):
            return False
        if stored_manifest != self._combo_manifest():
            return False
        return all(builder.is_ready() for builder in self._group_builders.values())

    def _build_grouped(self):
        """构建所有字段组，校验共同几何后写组合 manifest 与组合 READY。"""
        log.info("Building grouped decoded cache to %s", self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # 仅在组合确实需要重建时撤销旧 READY，避免 non-rank0 在旧 READY 仍存在时
        # 提前把「尚未重建完成的组合」当作就绪放行（例如 preprocess version
        # 变化导致新组目录尚未构建完成时）；反之，组合已完整时保留 READY，
        # 避免其它 rank 的「轮询到 READY → load()」窗口被这次撤销打断。
        if not self._combo_cache_is_valid():
            old_ready = self.cache_dir / "READY"
            if old_ready.exists():
                old_ready.unlink()

        readers: dict[str, DiskDecodedCacheReader] = {}
        for name, builder in self._group_builders.items():
            if builder.is_ready():
                line = f"[rolling_cache] 字段组 '{name}' 复用缓存: {builder.cache_dir}"
                log.info("%s", line)
                print(line, flush=True)
            else:
                line = f"[rolling_cache] 字段组 '{name}' 构建缓存: {builder.cache_dir}"
                log.info("%s", line)
                print(line, flush=True)
            readers[name] = builder.build()
        merged = MergedCacheReader(readers)
        self._write_combo_manifest_and_ready(merged)
        return merged

    def _combo_manifest(self) -> dict:
        groups = {}
        for name, spec in self.field_groups.items():
            fields = list(spec["fields"])
            if name == self._global_step_owner and "__global_step__" not in fields:
                fields = fields + ["__global_step__"]
            groups[name] = {
                "digest": self._group_digs.get(name),
                "fields": fields,
            }
        return {
            "version": 1,
            "preprocess_version": PREPROCESS_VERSION,
            "dataset_fingerprint": self.dataset_fingerprint,
            "sample_mapping_digest": self.mapping_digest,
            "num_frames": self.num_steps,
            "frames_per_shard": self._group_builders[
                next(iter(self._group_builders))
            ].frames_per_shard,
            "shard_ranges": self._group_builders[
                next(iter(self._group_builders))
            ].make_spec()["shard_ranges"],
            "global_step_owner": self._global_step_owner,
            "groups": groups,
        }

    def _write_combo_manifest_and_ready(self, merged) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        _json_write(self.cache_dir / "cache_manifest.json", self._combo_manifest())
        ready_tmp = self.cache_dir / "READY.tmp"
        ready_tmp.write_text(f"{self.num_steps}\n", encoding="utf-8")
        ready_tmp.replace(self.cache_dir / "READY")

    def load(self):
        if self._group_builders is None:
            reader = DiskDecodedCacheReader.from_cache(
                self.cache_dir, self.builder.open_shard_cache_size
            )
            reader.validate_schema(self.builder.make_spec())
            return reader
        return self._load_grouped()

    def _load_grouped(self):
        # 组合 READY 与组合 manifest 是组合缓存可用性的边界：二者都必须存在。
        combo_ready = self.cache_dir / "READY"
        if not combo_ready.is_file():
            raise DecodedCacheValidationError(
                f"grouped cache missing READY: {combo_ready}"
            )
        combo_manifest_path = self.cache_dir / "cache_manifest.json"
        if not combo_manifest_path.is_file():
            raise DecodedCacheValidationError(
                f"grouped cache missing cache_manifest.json: {combo_manifest_path}"
            )
        stored_manifest = _json_read(combo_manifest_path)
        expected_manifest = self._combo_manifest()
        # 逐字段校验组装关系，防止合法 JSON 的恶意/意外篡改绕过校验。
        if stored_manifest != expected_manifest:
            raise DecodedCacheSchemaError(
                "grouped cache_manifest does not match expected assembly; "
                f"stored={stored_manifest!r} expected={expected_manifest!r}"
            )

        readers: dict[str, DiskDecodedCacheReader] = {}
        for name, builder in self._group_builders.items():
            readers[name] = DiskDecodedCacheReader.from_cache(
                self._group_dirs[name], builder.open_shard_cache_size
            )
            readers[name].validate_schema(builder.make_spec())
        return MergedCacheReader(readers)

    def is_ready(self) -> bool:
        if self._group_builders is None:
            return (self.cache_dir / "READY").is_file()
        return (self.cache_dir / "READY").is_file()

    def reader(self):
        if self._cached_reader is None:
            self._cached_reader = self.load()
        return self._cached_reader

    def episode_of(self, global_step: int) -> tuple[int, int]:
        return self.source.episode_of(global_step)
