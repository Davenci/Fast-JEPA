"""Verify rank sharding, one-writer evaluation caches and early-stop shutdown."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as distributed
import torch.multiprocessing as multiprocessing
from torch.utils.data import DataLoader

from rolling_cache.distributed_forklift_cache import (
    close_forklift_datasets,
    load_sample_cache,
    shutdown_forklift_loaders,
)
from rolling_cache.forklift_adapter import (
    CacheBuildOptions,
    RollingOptions,
    build_sample_cache,
    create_evaluation_dataset,
    create_training_dataset,
)
from test_forklift_adapter import SyntheticForklift, create_synthetic_source

root = Path(__file__).resolve().parents[2]


def check_rank_samples(dataset, loader) -> None:
    for epoch in range(3):
        dataset.set_epoch(epoch)
        observed = [int(value) for batch in loader for value in batch["action"][:, 0, 0].tolist()]
        if len(observed) != 16 or len(set(observed)) != 16:
            raise AssertionError((epoch, observed))
        samples = [None, None]
        distributed.all_gather_object(samples, observed)
        combined = [value for rank_values in samples for value in rank_values]
        if sorted(combined) != list(range(32)):
            raise AssertionError((epoch, samples))


def check_evaluation_cache(raw, directory: Path, rank: int) -> None:
    options = CacheBuildOptions(directory / "evaluation", build_workers=1, frames_per_shard=16)
    cache = build_sample_cache(raw, options)
    original_build = cache.build

    def record_build():
        (directory / f"evaluation-builder-{rank}").write_text("built\n")
        return original_build()

    cache.build = record_build
    distributed.barrier()
    with patch("rolling_cache.forklift_adapter.build_sample_cache", return_value=cache):
        evaluation = create_evaluation_dataset(raw, options, wait_timeout_s=30)
        if len(evaluation) != 32:
            raise AssertionError(len(evaluation))
        torch.testing.assert_close(evaluation[17]["action"], raw[17]["action"])
        loader = DataLoader(
            evaluation,
            batch_size=2,
            num_workers=2,
            persistent_workers=True,
            multiprocessing_context="spawn",
        )
        try:
            batch = next(iter(loader))
            expected = torch.stack([raw[0]["action"], raw[1]["action"]])
            torch.testing.assert_close(batch["action"], expected)
        finally:
            shutdown_forklift_loaders([loader])
    distributed.barrier()
    if not (directory / "evaluation-builder-0").is_file():
        raise AssertionError("Rank 0 did not build the evaluation cache")
    if (directory / "evaluation-builder-1").exists():
        raise AssertionError("Rank 1 rebuilt the evaluation cache")


def check_spawned_consumers(dataset, raw, directory: Path, rank: int) -> None:
    layout = dataset.roll_reader.cache_dir / "layout.json"
    layout_inode = layout.stat().st_ino
    sentinel = dataset.roll_reader.cache_dir / "parent-layout-sentinel"
    if rank == 0:
        sentinel.write_text("parent initialized this layout\n")
    distributed.barrier()
    loader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=2,
        persistent_workers=True,
        multiprocessing_context="spawn",
        prefetch_factor=2,
    )
    succeeded = False
    try:
        check_rank_samples(dataset, loader)
        if layout.stat().st_ino != layout_inode or not sentinel.is_file():
            raise AssertionError("Spawn workers replaced or cleared the parent layout")
        check_evaluation_cache(raw, directory, rank)
        dataset.set_epoch(3)
        iterator = iter(loader)
        next(iterator)
        workers = list(loader._iterator._workers)
        succeeded = True
    finally:
        close_forklift_datasets([loader], dataset, synchronize=succeeded)
    if any(worker.is_alive() for worker in workers):
        raise AssertionError("DataLoader workers survived early-stop cleanup")
    (directory / f"rank-{rank}.json").write_text(
        json.dumps({"rank": rank, "epochs": 3, "samples_per_epoch": 16, "early_stop": True})
    )


def distributed_case(rank: int, directory_name: str) -> None:
    directory = Path(directory_name)
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        OMP_NUM_THREADS="1",
    )
    torch.set_num_threads(1)
    distributed.init_process_group(
        "gloo",
        init_method=f"file://{directory / 'rendezvous'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    dataset = None
    try:
        with patch("rolling_cache.forklift_adapter.create_sample_source", create_synthetic_source):
            raw = SyntheticForklift(directory / "source")
            options = RollingOptions(
                batch_size=2,
                window_size=8,
                num_loaders=2,
                memory_budget_gib=0.1,
                shm_root=directory / "shared_memory",
                namespace="two-rank-test",
                wait_timeout_s=30,
            )
            dataset = create_training_dataset(
                raw,
                CacheBuildOptions(directory / "cache", build_workers=1, frames_per_shard=16),
                options,
            )
            check_spawned_consumers(dataset, raw, directory, rank)
    finally:
        if dataset is not None:
            dataset.close()
        distributed.destroy_process_group()


class DistributedForkliftTests(unittest.TestCase):
    def test_two_ranks_share_cache_without_repeating_samples(self) -> None:
        with tempfile.TemporaryDirectory(prefix="forklift-ddp-", dir=root / ".tmp") as directory:
            multiprocessing.spawn(distributed_case, args=(directory,), nprocs=2, join=True)
            for rank in range(2):
                result = json.loads((Path(directory) / f"rank-{rank}.json").read_text())
                self.assertEqual(result["samples_per_epoch"], 16)
                self.assertTrue(result["early_stop"])

    def test_resumed_trainer_uses_a_fresh_rolling_epoch(self) -> None:
        from rolling_cache.forklift_runtime import RollingEpochCallback

        observed = []
        dataset = SimpleNamespace(set_epoch=observed.append)
        callback = RollingEpochCallback(dataset)
        for epoch in (4, 5):
            callback.on_train_epoch_start(SimpleNamespace(current_epoch=epoch), None)
        self.assertEqual(observed, [0, 1])

    def test_evaluation_wait_has_a_deadline(self) -> None:
        class IncompleteCache:
            cache_dir = root / ".tmp" / "not-ready"

            def is_ready(self):
                return False

        with (
            patch(
                "rolling_cache.distributed_forklift_cache.resolve_rolling_process_info",
                return_value={"rank": 1},
            ),
            patch(
                "rolling_cache.distributed_forklift_cache.time.monotonic", side_effect=[0.0, 2.0]
            ),
        ):
            with self.assertRaisesRegex(TimeoutError, "Rank 0 did not finish"):
                load_sample_cache(IncompleteCache(), 1.0)


if __name__ == "__main__":
    unittest.main()
