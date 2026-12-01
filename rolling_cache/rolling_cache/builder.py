"""磁盘解码缓存的写侧：``DiskDecodedCacheBuilder`` 与构建 worker。

负责分片缓存的并发构建、断点续建、原子 READY 发布，以及写闸（限制并发 msync/rename）。
读侧见 ``reader.py``；容量报告见 ``capacity.py``。均通过 ``disk_cache.py`` 再导出，
保持旧的 ``from rolling_cache.disk_cache import ...`` 路径不变。
"""

from __future__ import annotations

import fcntl
import logging
import multiprocessing
import os
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

from rolling_cache.capacity import (
    cache_capacity_report,
    ensure_cache_capacity,
    log_build_config_and_suggestion,
    log_cache_capacity,
)
from rolling_cache.geometry import (
    DecodedCacheError,
    DecodedCacheSchemaError,
    DecodedCacheValidationError,
    DEFAULT_BUILD_WORKERS,
    DEFAULT_CAPACITY_SAFETY_FACTOR,
    DEFAULT_OPEN_SHARD_CACHE_SIZE,
    DEFAULT_WRITE_CONCURRENCY,
    INTERNAL_PROGRESS_INTERVAL,
    PREPROCESS_VERSION,
    field_frame_bytes,
    plan_strict_shard_ranges,
    shard_expected_bytes,
    shard_file_name,
    total_cache_bytes,
    _json_read,
    _json_write,
)
from rolling_cache.reader import DiskDecodedCacheReader, field_specs_match

log = logging.getLogger(__name__)

# 构建进度纯文本日志的打印间隔（累计帧数）；重定向/后台也能看到进度。
PROGRESS_REPORT_EVERY_FRAMES = 2_000


class ShardWriteGate:
    """限制解码缓存构建 worker 之间的并发磁盘写区段数量。"""

    def __init__(self, cache_dir: Path, n: int = DEFAULT_WRITE_CONCURRENCY):
        slot_dir = Path(cache_dir) / ".write_slots"
        slot_dir.mkdir(parents=True, exist_ok=True)
        self._slots = [slot_dir / f"slot-{i}.lock" for i in range(max(1, int(n)))]
        self._fd = None

    def acquire(self) -> None:
        while True:
            for slot in self._slots:
                fd = open(slot, "w")
                try:
                    fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    fd.close()
                    continue
                self._fd = fd
                return
            time.sleep(0.2)

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd.fileno(), fcntl.LOCK_UN)
            finally:
                self._fd.close()
                self._fd = None


class DiskDecodedCacheBuilder:
    """协调分片缓存构建，支持断点续建与原子完成。

    构造函数接收一个 ``decode_fn`` 可调用对象，签名为
    ``decode_fn(indices: np.ndarray) -> dict[str, np.ndarray]``，按字段名返回每个
    字段解码出的一个帧。这使缓存独立于任何具体数据集 / 视频后端。
    """

    def __init__(
        self,
        cache_dir: Path,
        cache_root: Path,
        field_specs: dict,
        num_frames: int,
        frames_per_shard: int,
        decode_fn: Callable[[np.ndarray], dict[str, np.ndarray]],
        *,
        dataset_path: str = "",
        source_factory: Callable[[], Any] | None = None,
        open_shard_cache_size: int = DEFAULT_OPEN_SHARD_CACHE_SIZE,
        capacity_safety_factor: float = DEFAULT_CAPACITY_SAFETY_FACTOR,
        cache_build_workers: int = DEFAULT_BUILD_WORKERS,
        write_concurrency: int = DEFAULT_WRITE_CONCURRENCY,
        sample_mapping_digest: str | None = None,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_root = Path(cache_root)
        self.field_specs = field_specs
        self.num_frames = int(num_frames)
        self.frames_per_shard = int(frames_per_shard)
        self.decode_fn = decode_fn
        self.dataset_path = dataset_path
        self.source_factory = source_factory
        self.open_shard_cache_size = open_shard_cache_size
        self.capacity_safety_factor = capacity_safety_factor
        self.cache_build_workers = cache_build_workers
        self.write_concurrency = write_concurrency
        self.sample_mapping_digest = sample_mapping_digest

    def make_spec(self) -> dict:
        spec = {
            "preprocess_version": PREPROCESS_VERSION,
            "dataset_path": str(Path(self.dataset_path).expanduser().resolve(strict=False))
            if self.dataset_path
            else "",
            "num_frames": self.num_frames,
            "frames_per_shard": self.frames_per_shard,
            "fields": self.field_specs,
            "shard_ranges": plan_strict_shard_ranges(self.num_frames, self.frames_per_shard),
        }
        if self.sample_mapping_digest is not None:
            spec["sample_mapping_digest"] = self.sample_mapping_digest
        return spec

    def is_ready(self) -> bool:
        """该缓存目录是否已有完整 READY（可用于构建前判断复用/重建）。"""
        return (self.cache_dir / "READY").is_file()

    def build(self) -> DiskDecodedCacheReader:
        ready_path = self.cache_dir / "READY"
        if ready_path.is_file():
            reader = DiskDecodedCacheReader.from_cache(
                self.cache_dir, self.open_shard_cache_size
            )
            # 完整校验请求的 spec 与已有缓存是否一致：字段 schema、num_frames、
            # frames_per_shard、shard_ranges、dataset_path 与 sample_mapping_digest。
            # 任一不一致都应报错而非静默复用（frames_per_shard 单独给出更友好的提示）。
            expected = self.make_spec()
            cached_fps = int(reader.manifest["frames_per_shard"])
            if cached_fps != self.frames_per_shard:
                raise DecodedCacheSchemaError(
                    "Decoded cache is already complete but frames_per_shard does not match: "
                    f"cached frames_per_shard={cached_fps}, "
                    f"requested frames_per_shard={self.frames_per_shard}. "
                    "Refusing to rebuild. Please align frames_per_shard to the existing "
                    f"cache ({cached_fps}), or delete the cache directory to rebuild "
                    f"with frames_per_shard={self.frames_per_shard}."
                )
            reader.validate_schema(expected)
            return reader

        spec = self.make_spec()
        state_path = self.cache_dir / "build_state.json"
        state = _json_read(state_path) if state_path.is_file() else None
        if state is None:
            if list(self.cache_dir.rglob("*.dat")):
                raise DecodedCacheValidationError(
                    f"Orphaned decoded-cache shards exist without build state: {self.cache_dir}"
                )
        else:
            # 仅当规格仍匹配时才续建被中断的构建。
            self._compare_expected(state["spec"], spec)

        report = cache_capacity_report(
            self.cache_root,
            self.cache_dir,
            spec["fields"],
            spec["num_frames"],
            spec["shard_ranges"],
            safety_factor=self.capacity_safety_factor,
        )
        log_cache_capacity(report)
        log_build_config_and_suggestion(
            spec,
            cache_dir=self.cache_dir,
            cache_build_workers=self.cache_build_workers,
            estimated_bytes=total_cache_bytes(spec["fields"], spec["num_frames"]),
        )
        ensure_cache_capacity(report)

        self._prepare_dirs(spec)
        _json_write(state_path, {"spec": spec, "state": "building"})
        self._build_shards(spec)
        self._validate_built_shards(spec)
        manifest = {
            **spec,
            "estimated_bytes": total_cache_bytes(spec["fields"], spec["num_frames"]),
        }
        _json_write(self.cache_dir / "manifest.json", manifest)
        ready_tmp = self.cache_dir / "READY.tmp"
        ready_tmp.write_text(f"{manifest['num_frames']}\n", encoding="utf-8")
        ready_tmp.replace(ready_path)
        _json_write(state_path, {"spec": spec, "state": "ready"})
        return DiskDecodedCacheReader.from_cache(self.cache_dir, self.open_shard_cache_size)

    @staticmethod
    def _compare_expected(spec: dict, expected: dict) -> None:
        for key in ("preprocess_version", "dataset_path", "num_frames", "frames_per_shard"):
            if spec.get(key) != expected.get(key):
                raise DecodedCacheSchemaError(
                    f"Cache spec mismatch at {key}: {spec.get(key)!r} != {expected.get(key)!r}"
                )
        field_specs_match(spec.get("fields"), expected.get("fields"))
        if spec.get("shard_ranges") != expected.get("shard_ranges"):
            raise DecodedCacheSchemaError("Cache spec shard_ranges mismatch")
        if spec.get("sample_mapping_digest") != expected.get("sample_mapping_digest"):
            raise DecodedCacheSchemaError(
                "Cache spec sample_mapping_digest mismatch: "
                f"{spec.get('sample_mapping_digest')!r} != {expected.get('sample_mapping_digest')!r}"
            )

    def _prepare_dirs(self, spec: dict) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for key in spec["fields"]:
            (self.cache_dir / key.replace("/", "_")).mkdir(parents=True, exist_ok=True)

    def _build_shards(self, spec: dict) -> None:
        num_shards = len(spec["shard_ranges"])
        num_workers = min(max(1, int(self.cache_build_workers)), num_shards)
        report_every = INTERNAL_PROGRESS_INTERVAL
        if num_workers <= 1:
            self._build_serial(spec, report_every)
            return
        self._build_parallel(spec, num_workers, report_every)

    @staticmethod
    def _monitor_build_progress(progress_queue, workers, total_frames: int) -> None:
        from tqdm import tqdm

        completed = 0
        error_message = None
        # 纯文本进度（不依赖 tqdm 原地刷新，重定向/后台也能看到）。
        # 每累计 REPORT_EVERY_FRAMES 帧打印一行，避免刷屏。
        cumulative_frames = 0
        next_report = PROGRESS_REPORT_EVERY_FRAMES
        try:
            with tqdm(total=total_frames, desc="Building decoded cache", unit="frame") as pbar:
                while completed < len(workers):
                    try:
                        message = progress_queue.get(timeout=5)
                    except queue.Empty:
                        for worker in workers:
                            if not worker.is_alive():
                                exitcode = getattr(worker, "exitcode", None)
                                if exitcode not in (None, 0):
                                    error_message = (
                                        "decoded-cache worker exited with "
                                        f"exitcode={exitcode}"
                                    )
                                    break
                        if error_message:
                            break
                        pbar.refresh()
                        continue

                    kind = message[0]
                    if kind == "progress":
                        pbar.update(int(message[1]))
                        cumulative_frames += int(message[1])
                        while cumulative_frames >= next_report:
                            line = (
                                "Building decoded cache: %d/%d frames (%.1f%%)"
                                % (
                                    cumulative_frames,
                                    total_frames,
                                    100.0 * cumulative_frames / total_frames,
                                )
                            )
                            log.info("%s", line)
                            print(line, flush=True)
                            next_report += PROGRESS_REPORT_EVERY_FRAMES
                    elif kind == "shard_done":
                        line = "Decoded-cache shard %d ready: frames [%d, %d)" % message[1:]
                        log.info("%s", line)
                        print(line, flush=True)
                    elif kind == "error":
                        error_message = f"Decoded-cache worker {message[1]} failed:\n{message[2]}"
                        break
                    elif kind == "done":
                        completed += 1
        finally:
            if error_message:
                for worker in workers:
                    if worker.is_alive():
                        terminate = getattr(worker, "terminate", None)
                        if callable(terminate):
                            terminate()
            for worker in workers:
                worker.join(timeout=30)
                if worker.is_alive():
                    kill = getattr(worker, "kill", None)
                    if callable(kill):
                        kill()
                    worker.join()
            close = getattr(progress_queue, "close", None)
            if callable(close):
                close()
            join_thread = getattr(progress_queue, "join_thread", None)
            if callable(join_thread):
                join_thread()

        if error_message:
            raise DecodedCacheError(error_message)

        failed = [
            worker
            for worker in workers
            if not worker.is_alive() and getattr(worker, "exitcode", 0) not in (0, None)
        ]
        if failed:
            details = ", ".join(
                f"exitcode={getattr(worker, 'exitcode', None)}" for worker in failed
            )
            raise DecodedCacheError(f"decoded-cache worker exited abnormally: {details}")

    def _worker_args(self, worker_id: int, shard_ids: list[int], progress_queue) -> tuple:
        # 多 worker spawn 时优先传可 pickle 的 source_factory：spawn 出的独立进程
        # 在子进程内重建 source（干净的视频解码器），而非反序列化父进程的
        # decode_fn 绑定对象。单 worker（线程）仍直接用 decode_fn。
        decode_provider = self.source_factory if self.source_factory is not None else self.decode_fn
        return (
            worker_id,
            self.field_specs,
            decode_provider,
            str(self.cache_dir),
            self.make_spec(),
            shard_ids,
            progress_queue,
            INTERNAL_PROGRESS_INTERVAL,
            self.write_concurrency,
        )

    def _build_serial(self, spec: dict, report_every: int) -> None:
        progress_queue: queue.Queue = queue.Queue()
        worker = threading.Thread(
            target=disk_cache_worker,
            args=self._worker_args(0, list(range(len(spec["shard_ranges"]))), progress_queue),
            name="decoded-cache-builder-0",
            daemon=True,
        )
        worker.start()
        self._monitor_build_progress(progress_queue, [worker], spec["num_frames"])

    def _build_parallel(self, spec: dict, num_workers: int, report_every: int) -> None:
        ctx = multiprocessing.get_context("spawn")
        progress_queue = ctx.Queue()
        shard_ids = list(range(len(spec["shard_ranges"])))
        # 尽量均匀分配：worker 数 = min(num_workers, num_shards)，每 worker 至少 1 个
        # shard，多余 shard 均匀分摊，使每 worker 的 shard 数差不超过 1。
        # 避免原定长 block_size 方案在 num_shards 略大于 num_workers 时进位
        # （如 49 shard / 48 worker → block_size=2 → 仅 25 worker）。
        n_workers = min(num_workers, len(shard_ids))
        per_worker, extra = divmod(len(shard_ids), n_workers)
        assignments = []
        idx = 0
        for w in range(n_workers):
            size = per_worker + (1 if w < extra else 0)
            assignments.append(shard_ids[idx : idx + size])
            idx += size
        processes = []
        for worker_id, assigned in enumerate(assignments):
            if not assigned:
                continue
            process = ctx.Process(
                target=disk_cache_worker,
                args=self._worker_args(worker_id, assigned, progress_queue),
            )
            process.start()
            processes.append(process)
            log.info(
                "Started decoded-cache worker %d pid=%d shards=%d",
                worker_id,
                process.pid,
                len(assigned),
            )
        self._monitor_build_progress(progress_queue, processes, spec["num_frames"])

    def _validate_built_shards(self, spec: dict) -> None:
        for key, spec_item in spec["fields"].items():
            field_dir = self.cache_dir / key.replace("/", "_")
            for shard_id, (start_idx, end_idx) in enumerate(spec["shard_ranges"]):
                path = field_dir / shard_file_name(shard_id)
                if not path.is_file():
                    raise DecodedCacheValidationError(f"Missing completed shard: {path}")
                expected = field_frame_bytes(spec_item) * (end_idx - start_idx)
                if path.stat().st_size != expected:
                    raise DecodedCacheValidationError(
                        f"Invalid shard size for {path}: {path.stat().st_size} != {expected}"
                    )


def _call_decode_step(source: Any, gi: int, domain_fields: list[str]) -> dict:
    """调用 source.decode_step，优先传 fields 子集；旧签名则回退完整解码。

    ``domain_fields`` 为本组领域字段（不含 ``__global_step__``）。字段级复用下，
    单组时 domain_fields == 完整领域字段，传 fields 与完整解码等价；分组时
    domain_fields 是本组子集，使 source 能跳过无关字段（尤其视频）的解码。
    """
    try:
        return source.decode_step(gi, fields=domain_fields)
    except TypeError as exc:
        # 仅当是「意外关键字参数 fields」时回退，避免吞掉真正的解码错误。
        if "fields" not in str(exc):
            raise
        return source.decode_step(gi)


def disk_cache_worker(
    worker_id: int,
    field_specs: dict,
    decode_provider: Callable[..., Any],
    cache_dir: str,
    spec: dict,
    shard_ids: list[int],
    progress_queue,
    report_every: int = INTERNAL_PROGRESS_INTERVAL,
    write_concurrency: int = DEFAULT_WRITE_CONCURRENCY,
):
    """在派生的进程或线程中构建一个或多个完整的 shard。

    ``decode_provider`` 是以下之一：
    - 一个 ``decode_fn`` 可调用对象 ``(indices) -> {field: ndarray}``（单 worker /
      线程路径），或
    - 一个 ``source_factory`` 可调用对象 ``() -> SampleSource``（多 worker 派生
      路径）：该工厂会*在这个（可能是派生的）进程内部*被调用，以重建一个干净的
      ``SampleSource``，再从中派生一个本地 ``decode_fn``。这模仿了 AGN 模式：
      在 worker 内重建 source，使复用的 /dev/shm 与视频解码器状态被重新初始化。
    """
    # 限制 worker 内的线程数，避免多 worker 时 torch/OpenBLAS 默认多线程导致线程
    # 爆炸、争抢 CPU 与上下文切换（与旧实现 configure_cache_worker_threads 一致）。
    for _env in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[_env] = "1"
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:  # noqa: BLE001, S110 - 无 torch 环境时忽略
        pass

    cache_dir = Path(cache_dir)
    ranges = spec["shard_ranges"]
    report_every = max(1, int(report_every or INTERNAL_PROGRESS_INTERVAL))
    written_since_report = 0
    write_gate = ShardWriteGate(cache_dir, int(write_concurrency))

    # 若传入的是 source_factory（无参调用返回含 decode_step 的 source），
    # 在 worker 内重建 source 并构造局部 decode_fn；否则直接当 decode_fn 用。
    decode_fn = decode_provider
    try:
        candidate = decode_provider()
    except TypeError:
        candidate = None
    if candidate is not None and hasattr(candidate, "decode_step"):
        source = candidate
        # 当前组的领域字段（字段级复用：worker 只请求本组字段，避免解码视频等无关字段）。
        domain_fields = [k for k in field_specs if k != "__global_step__"]

        def decode_fn(indices: np.ndarray) -> dict[str, np.ndarray]:
            # 批量路径：若 source 支持 decode_steps（一次解码一组连续帧），优先使用，
            # 构建缓存时把「每帧重新 av.open+seek」降为「一次 seek 顺序解码」（约 5x+）。
            # 否则回退逐帧 decode_step（保持旧行为）。
            if hasattr(source, "decode_steps"):
                batch = source.decode_steps(indices, fields=domain_fields or None)
                # 补 __global_step__ 回填。
                if "__global_step__" in field_specs:
                    batch["__global_step__"] = np.asarray(indices, dtype=np.int64)[:, None]
                return batch
            # 逐帧回退（旧 source / 普通 source）。
            out: dict[str, list] = {k: [] for k in field_specs}
            for gi in indices:
                sample = _call_decode_step(source, int(gi), domain_fields)
                for k in field_specs:
                    if k == "__global_step__":
                        continue
                    out.setdefault(k, []).append(sample[k])
                out.setdefault("__global_step__", []).append(np.array([int(gi)], dtype=np.int64))
            return {k: np.stack(v) for k, v in out.items()}

    try:
        for shard_id in shard_ids:
            start_idx, end_idx = ranges[shard_id]
            expected_sizes = shard_expected_bytes(field_specs, start_idx, end_idx)
            final_paths = {
                key: cache_dir / key.replace("/", "_") / shard_file_name(shard_id)
                for key in field_specs
            }

            if all(
                path.exists() and path.stat().st_size == expected_sizes[key]
                for key, path in final_paths.items()
            ):
                continue
            if any(
                path.exists() and path.stat().st_size != expected_sizes[key]
                for key, path in final_paths.items()
            ):
                bad = [
                    str(path)
                    for key, path in final_paths.items()
                    if path.exists() and path.stat().st_size != expected_sizes[key]
                ]
                raise RuntimeError("Existing cache shard has invalid size: " + ", ".join(bad))

            tmp_paths = {key: path.with_suffix(".dat.tmp") for key, path in final_paths.items()}
            mmaps = {}
            try:
                for key, spec_item in field_specs.items():
                    tmp_paths[key].unlink(missing_ok=True)
                    shape = (end_idx - start_idx, *tuple(spec_item["frame_shape"]))
                    mmaps[key] = np.memmap(
                        tmp_paths[key],
                        dtype=np.dtype(spec_item["dtype"]),
                        mode="w+",
                        shape=shape,
                    )
                global_indices = np.arange(start_idx, end_idx, dtype=np.int64)
                # 分小块 decode + 写，使进度条随解码推进而更新，而非等整 shard 解完
                # 才一次性上报（decode_steps 逐帧实现，拆批无额外 seek 成本）。
                batch_size = max(1, min(report_every, len(global_indices)))
                for offset in range(0, len(global_indices), batch_size):
                    sel = global_indices[offset:offset + batch_size]
                    batch_frame = decode_fn(sel)
                    for key, array in mmaps.items():
                        if key not in batch_frame:
                            raise DecodedCacheError(
                                f"decode_fn did not return cached field {key!r}"
                            )
                        array[offset:offset + len(sel)] = np.asarray(batch_frame[key])
                    written_since_report += len(sel)
                    if written_since_report >= report_every:
                        progress_queue.put(("progress", written_since_report))
                        written_since_report = 0

                write_gate.acquire()
                try:
                    for array in mmaps.values():
                        array.flush()
                    for key in mmaps:
                        if tmp_paths[key].stat().st_size != expected_sizes[key]:
                            raise RuntimeError(
                                f"Temporary shard {tmp_paths[key]} has size "
                                f"{tmp_paths[key].stat().st_size}, expected {expected_sizes[key]}"
                            )
                    del mmaps
                    mmaps = {}
                    for key, tmp_path in tmp_paths.items():
                        os.replace(tmp_path, final_paths[key])
                finally:
                    write_gate.release()
                progress_queue.put(("shard_done", shard_id, start_idx, end_idx))
            finally:
                for array in mmaps.values():
                    try:
                        array.flush()
                    except Exception:
                        pass
                for tmp_path in tmp_paths.values():
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except FileNotFoundError:
                        pass

        if written_since_report:
            progress_queue.put(("progress", written_since_report))
        progress_queue.put(("done", worker_id))
    except Exception:
        progress_queue.put(("error", worker_id, traceback.format_exc()))


__all__ = [
    "DiskDecodedCacheBuilder",
    "ShardWriteGate",
    "disk_cache_worker",
    "_call_decode_step",
]
