"""Reopen forklift rolling readers inside spawn workers without resetting layouts."""

from __future__ import annotations

from pathlib import Path

from rolling_cache.ipc import configure_linux_abstract_sockets
from rolling_cache.reader import DiskDecodedCacheReader
from rolling_cache.rolling_cache import RollingDecodedCacheReader
from rolling_cache.rolling_dataset import RollingShardedDataset

reader_option_names = (
    "batch_size",
    "seed",
    "num_loaders",
    "window_size",
    "pool_slots",
    "wait_timeout_s",
    "stall_warn_after_s",
    "stall_repeat_s",
    "stall_timeout_s",
    "world_size",
    "rank",
    "local_world_size",
    "local_rank",
    "is_main_process",
)


def reader_attachment(reader: RollingDecodedCacheReader) -> dict:
    if not reader._initialized:
        raise RuntimeError("Initialize the forklift rolling layout before spawning workers")
    if reader._producer_thread is not None:
        raise RuntimeError("Spawn workers before consuming the rolling dataset")
    return {
        "cache_dir": reader.disk_reader.cache_dir,
        "open_shard_cache_size": reader.disk_reader.open_shard_cache_size,
        "shared_layout": reader.cache_dir,
        "options": {
            **{name: getattr(reader, name) for name in reader_option_names},
            "shm_root": reader._base_shm_root,
            "namespace": reader.cache_dir.parent.name,
        },
    }


class ForkliftWorkerReader(RollingDecodedCacheReader):
    """Attach to the rank parent's existing layout; workers never own initialization."""

    def _initialize(self) -> None:
        if self._initialized:
            return
        self._wait_for_layout()
        self._validate_layout()
        for slot_id in range(self.pool_slots):
            self._slot_arrays[slot_id] = self._open_slot_arrays(slot_id, writable=False)
            self._slot_lock_files[slot_id] = open(self._slot_dir(slot_id) / ".io.lock", "r+")
        self._initialized = True


class ForkliftRollingDataset(RollingShardedDataset):
    """Serialize only the decoded reader contract, processor and shared epoch tensor."""

    def __getstate__(self) -> dict:
        return {
            "attachment": reader_attachment(self.roll_reader),
            "processor": self.processor,
            "step_to_processor_inputs": self.step_to_processor_inputs,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "shared_epoch": self._shared_epoch,
            "next_local_epoch": self._next_local_epoch,
        }

    def __setstate__(self, state: dict) -> None:
        configure_linux_abstract_sockets()
        attachment = state["attachment"]
        self.disk_reader = DiskDecodedCacheReader.from_cache(
            attachment["cache_dir"], attachment["open_shard_cache_size"]
        )
        self.roll_reader = ForkliftWorkerReader(self.disk_reader, **attachment["options"])
        if self.roll_reader.cache_dir != Path(attachment["shared_layout"]):
            raise RuntimeError("Spawn worker resolved a different shared rolling layout")
        self.roll_reader.initialize()
        self.processor = state["processor"]
        self.step_to_processor_inputs = state["step_to_processor_inputs"]
        self.batch_size = state["batch_size"]
        self.seed = state["seed"]
        self._shared_epoch = state["shared_epoch"]
        self._next_local_epoch = state["next_local_epoch"]
        self.sample_source = None
        self.sample_cache = None
