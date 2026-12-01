"""RollingDecodedCacheReader 的「初始化与布局」mixin。

负责 /dev/shm 根目录解析、schema digest、layout.json 生成与校验、run 目录清理/加锁、
slot 文件路径与 memmap 打开。这些方法只依赖 ``self.disk_reader`` / ``self.pool_capacity``
等已在 ``__init__`` 建立的字段，通过 mixin 供主类组合，避免把 ``rolling_cache.py``
撑到上千行。

不 import 主类，避免循环依赖；由 ``rolling_cache.py`` 组合进主类。
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from rolling_cache._util import _LAYOUT_VERSION, _DEFAULT_SHM_MOUNT, _safe_key
from rolling_cache.errors import (
    RollingDecodedCacheError,
    RollingPoolCapacityError,
    RollingStateError,
)
from rolling_cache.geometry import (
    field_frame_bytes,
    _json_read,
    _json_write,
)
from rolling_cache.process_info import (
    _is_init_owner,
    _nearest_existing_mount,
)


class LayoutMixin:
    """layout 相关方法；由 :class:`RollingDecodedCacheReader` 组合。"""

    def _resolve_shm_root(
        self,
        shm_root: str | Path | None,
        namespace: str | None = None,
    ) -> Path:
        base = (
            Path(shm_root) if shm_root is not None else _DEFAULT_SHM_MOUNT / "rolling_cache"
        )
        self._base_shm_root = base
        self._has_run_dir = shm_root is not None
        self._sweep_sibling_runs = (
            self._has_run_dir and base.parent == _DEFAULT_SHM_MOUNT / "rolling_cache"
        )
        schema_digest = self._schema_digest()
        # 显式 namespace 优先（多数据集/多字段组的稳定隔离键）；否则回退旧的
        # cache_dir 最后一节名称（单数据集兼容路径）。
        if namespace is not None:
            source_name = namespace
        else:
            source_name = Path(self.disk_reader.cache_dir).name
        return base / source_name / schema_digest

    def _stop_flag_path(self) -> Path:
        """跨进程关闭信号文件，由主进程 ``close()`` 写入。

        producer 线程运行在 DataLoader worker 子进程里，主进程 ``close()`` 设置
        ``threading.Event`` 只作用于本进程持有的对象副本，子进程看不到。因此关闭信号
        必须有跨进程载体：worker 侧的 producer 轮询这个文件，从而实现「主进程收尾时
        停掉所有 worker 的 producer」。
        """
        return self._shm_root / ".producer_stop"

    def _stop_requested(self) -> bool:
        """本进程是否已被要求停止生产（线程事件或跨进程关闭文件任一命中）。"""
        stop_event = getattr(self, "_producer_stop", None)
        if stop_event is not None and stop_event.is_set():
            return True
        shm_root = getattr(self, "_shm_root", None)
        if shm_root is None:
            return False
        try:
            return (Path(shm_root) / ".producer_stop").is_file()
        except OSError:
            return False

    def _schema_digest(self) -> str:
        fields = {
            key: {"dtype": spec["dtype"], "frame_shape": spec["frame_shape"]}
            for key, spec in sorted(self.disk_reader.field_specs.items())
        }
        payload = json.dumps(
            {
                "version": _LAYOUT_VERSION,
                "capacity": self.pool_capacity,
                "slots": self.pool_slots,
                "generation_stride": self._generation_stride,
                "fields": fields,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _layout_dict(self) -> dict:
        return {
            "version": _LAYOUT_VERSION,
            "schema_digest": self._schema_digest(),
            "capacity": self.pool_capacity,
            "num_loaders": self.num_loaders,
            "window_size": self.window_size,
            "pool_slots": self.pool_slots,
            "generation_stride": self._generation_stride,
            "shuffle_mode": "full_permutation",
            "keep_raw_dtype": True,
            "fields": {
                key: {"frame_shape": spec["frame_shape"], "dtype": spec["dtype"]}
                for key, spec in sorted(self.disk_reader.field_specs.items())
            },
        }

    def _estimated_pool_bytes(self) -> int:
        return sum(
            self.pool_capacity * field_frame_bytes(spec)
            for spec in self.disk_reader.field_specs.values()
        )

    def _check_shm_capacity(self) -> None:
        import psutil

        required = self._estimated_pool_bytes() * self.pool_slots
        mount = _nearest_existing_mount(self._shm_root)
        usage = psutil.disk_usage(mount)
        if required > usage.free * 0.8:
            raise RollingPoolCapacityError(
                "Insufficient /dev/shm space for rolling decoded-cache pool: "
                f"required={required / 1e9:.2f}GB, free={usage.free / 1e9:.2f}GB, "
                f"mount={mount}"
            )

    def _lock_run_dir(self) -> None:
        self._base_shm_root.mkdir(parents=True, exist_ok=True)
        lock_path = self._base_shm_root / ".run.lock"
        self._run_lock_file = open(lock_path, "w")
        try:
            fcntl.flock(self._run_lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._run_lock_file.close()
            self._run_lock_file = None
            raise RollingStateError(
                f"another rolling-cache run is already active in {self._base_shm_root}"
            )

    def _clear_stale_run_dirs(self) -> None:
        if not self._sweep_sibling_runs:
            return
        cache_root = self._base_shm_root.parent
        try:
            children = list(cache_root.iterdir())
        except FileNotFoundError:
            return
        for child in children:
            if not child.is_dir() or child.resolve() == self._base_shm_root.resolve():
                continue
            lock_file = child / ".run.lock"
            try:
                fd = open(lock_file, "w")
            except FileNotFoundError:
                shutil.rmtree(child, ignore_errors=True)
                continue
            try:
                fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fd.close()
                continue
            fd.close()
            shutil.rmtree(child, ignore_errors=True)

    def _clear_run_dir_contents(self) -> None:
        if not self._base_shm_root.is_dir():
            return
        for child in self._base_shm_root.iterdir():
            if child.name == ".run.lock":
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)

    def _clear_own_run_dir(self) -> None:
        """清空**本次 run 专属**的 ``_shm_root`` 目录内容（slot-*/acks/layout.json 等）。

        只清除 ``/dev/shm/rolling_cache/{source_name}/{schema_digest}`` 这一级目录里的旧
        文件，不触碰其他数据集或 schema 的兄弟目录，也不清理 ``_base_shm_root`` 本身。这
        让每次启动都从干净布局开始，顺带丢弃上一轮残留的旧格式 ack / slot 数据。

        仅在持有 ``.init.lock`` 互斥锁的 owner（rank0 worker0）中调用。
        """
        if not self._shm_root.is_dir():
            return
        for child in self._shm_root.iterdir():
            if child.name == ".init.lock":
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)

    def _initialize(self) -> None:
        if self._initialized:
            return

        # 初始化 / 清理 / 加锁只由 rank0 的 worker0（或 num_workers==0 的主线程）执行，
        # 其余 worker 与 rank>0 一样等待布局就绪，避免同一 rank 的多个 DataLoader worker
        # 并发清空 /dev/shm 或创建布局导致竞态。
        is_owner = self.is_main_process and _is_init_owner()

        if is_owner and self._has_run_dir:
            self._lock_run_dir()
            self._clear_stale_run_dirs()
            self._clear_run_dir_contents()

        self._shm_root.mkdir(parents=True, exist_ok=True)

        if is_owner:
            self._init_lock_file = open(self._shm_root / ".init.lock", "w")
            fcntl.flock(self._init_lock_file.fileno(), fcntl.LOCK_EX)
            try:
                # 启动时清空本次 run 专属目录的旧 slot/acks/layout，确保从干净布局开始。
                self._clear_own_run_dir()
                self._initialize_main()
            finally:
                fcntl.flock(self._init_lock_file.fileno(), fcntl.LOCK_UN)
        else:
            self._wait_for_layout()

        self._validate_layout()
        for slot_id in range(self.pool_slots):
            self._slot_arrays[slot_id] = self._open_slot_arrays(slot_id, writable=False)
            self._slot_lock_files[slot_id] = open(self._slot_dir(slot_id) / ".io.lock", "w")
        self._initialized = True

    def _initialize_main(self) -> None:
        layout_path = self._shm_root / "layout.json"
        if layout_path.exists():
            actual = _json_read(layout_path)
            self._validate_layout_dict_complete(actual)
            return

        self._check_shm_capacity()
        expected = self._layout_dict()

        for slot_id in range(self.pool_slots):
            slot_dir = self._slot_dir(slot_id)
            slot_dir.mkdir(parents=True, exist_ok=True)
            for key, spec in self.disk_reader.field_specs.items():
                path = slot_dir / f"{_safe_key(key)}.npy"
                shape = (self.pool_capacity, *tuple(spec["frame_shape"]))
                array = np.memmap(path, dtype=np.dtype(spec["dtype"]), mode="w+", shape=shape)
                array.flush()
                del array

        _json_write(layout_path, expected)

    def _wait_for_layout(self) -> None:
        layout_path = self._shm_root / "layout.json"
        deadline = time.monotonic() + self.wait_timeout_s
        poll = 0.05
        # 空等一整个 wait_timeout_s（默认 7200s）才报错几乎没有诊断价值，且会把一次
        # 真正的配置/竞态错误伪装成"训练卡住"。因此在宽限期后额外检查本次 run 目录
        # 是否真的被某个 owner 认领（存在 .run.lock 且被 flock 持有）：若没人认领，
        # 说明本进程等的是一个永远不会被创建的 layout —— 最典型的原因就是各 rank
        # 派生出的 shm_root 不一致（例如历史上用含 ${now:} 的 logdir 做身份，rank 间
        # 差 1 秒即分叉）。此时立即失败，并直接给出可执行的排查提示，而不是耗满超时。
        owner_grace_s = min(30.0, max(5.0, self.wait_timeout_s * 0.05))
        unowned_deadline = time.monotonic() + owner_grace_s
        while not layout_path.is_file():
            now = time.monotonic()
            if now >= deadline:
                raise RollingStateError(
                    f"Timed out waiting for rolling pool layout: {layout_path}"
                )
            # 目录被并发清理 / 尚未创建时，_has_claimed_owner 返回 False，但那时也可能
            # 只是 owner 正在启动，因此只在超过宽限期后才据此判定"无人认领"。
            if now >= unowned_deadline and not self._has_claimed_owner():
                self._raise_unowned_layout_error(layout_path)
            time.sleep(poll)

    def _has_claimed_owner(self) -> bool:
        """本次 run 目录是否已被某个 owner 进程持有（``.run.lock`` 被 flock 占住）。

        返回 ``True`` 表示有进程正在负责本目录的初始化，继续等待是合理的；
        ``False`` 表示没有 owner，layout 不会被创建。
        """
        lock_path = self._base_shm_root / ".run.lock"
        if not lock_path.is_file():
            return False
        try:
            fd = open(lock_path, "w")
        except OSError:
            # 目录不可写 / 被清理，视为无 owner。
            return False
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # 锁被别的进程持有 → 有 owner 在跑。
            return True
        except OSError:
            return False
        else:
            # 自己拿到了锁 → 当前无人持有，说明没有 owner 在初始化。
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
            return False
        finally:
            fd.close()

    def _raise_unowned_layout_error(self, layout_path: Path) -> None:
        from rolling_cache.process_info import _DEFAULT_SHM_MOUNT

        raise RollingStateError(
            "No rolling-cache owner is initializing this run directory, so the pool "
            f"layout will never appear: {layout_path}\n"
            f"  run_dir={self._base_shm_root} (no live .run.lock holder)\n"
            "This usually means different processes in the same launch derived "
            "DIFFERENT shm_root values, so each waits in its own empty directory.\n"
            "Common cause: deriving the shm root from a logdir containing "
            "${now:...} — each rank composes the config in its own process, so the "
            "timestamps can differ by a second and the hashes diverge entirely.\n"
            "Checks: (1) confirm every rank logs the SAME shm_root; "
            f"(2) list sibling run dirs under {_DEFAULT_SHM_MOUNT}/agn_rolling_cache "
            "to see whether multiple hashes exist for one launch; "
            "(3) make sure no other run is concurrently using the same /dev/shm root."
        )

    def _validate_layout(self) -> None:
        actual = _json_read(self._shm_root / "layout.json")
        self._validate_layout_dict_complete(actual)
        self._layout = actual

    @staticmethod
    def _validate_layout_dict(actual: dict) -> None:
        required = {
            "version",
            "schema_digest",
            "capacity",
            "num_loaders",
            "window_size",
            "pool_slots",
            "generation_stride",
            "shuffle_mode",
            "keep_raw_dtype",
            "fields",
        }
        missing = sorted(required - set(actual))
        if missing:
            raise RollingDecodedCacheError(f"Rolling pool layout is missing keys: {missing}")
        if actual["version"] != _LAYOUT_VERSION:
            raise RollingDecodedCacheError(
                f"Rolling pool layout version mismatch: {actual['version']} != {_LAYOUT_VERSION}"
            )
        if actual["shuffle_mode"] != "full_permutation" or not actual["keep_raw_dtype"]:
            raise RollingDecodedCacheError(
                "Rolling pool layout must use full_permutation and raw decoded-cache dtype"
            )

    def _validate_layout_dict_complete(self, actual: dict) -> None:
        self._validate_layout_dict(actual)
        expected = self._layout_dict()
        if actual["schema_digest"] != expected["schema_digest"]:
            raise RollingDecodedCacheError(
                "Rolling pool schema digest mismatch; decoded cache fields changed. "
                f"Remove {self._shm_root} and rebuild/restart."
            )

    def _slot_dir(self, slot_id: int) -> Path:
        return self._shm_root / f"slot-{slot_id}"

    def _slot_path(self, slot_id: int, key: str) -> Path:
        return self._slot_dir(slot_id) / f"{_safe_key(key)}.npy"

    def _open_slot_arrays(self, slot_id: int, *, writable: bool) -> dict[str, np.memmap]:
        arrays = {}
        for key, spec in self.disk_reader.field_specs.items():
            shape = (self.pool_capacity, *tuple(spec["frame_shape"]))
            arrays[key] = np.memmap(
                self._slot_path(slot_id, key),
                dtype=np.dtype(spec["dtype"]),
                mode="r+" if writable else "r",
                shape=shape,
            )
        return arrays

    def _slot_meta_path(self, slot_id: int) -> Path:
        return self._slot_dir(slot_id) / "meta.json"

    def _perm_path(self, slot_id: int) -> Path:
        return self._slot_dir(slot_id) / "perm.npy"


__all__ = ["LayoutMixin"]
