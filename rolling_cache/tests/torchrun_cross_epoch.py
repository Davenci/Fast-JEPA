"""用 torchrun 验证多 rank、多 worker 连续跨 epoch 的 rolling cache。

该文件是独立冒烟脚本，不会被普通 pytest 自动收集。运行方式见
``docs/跨epoch卡住问题分析.md``。
"""

from __future__ import annotations

import os
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from rolling_cache import RollingShardedDataset, StepSampleCache


ROOT = Path(os.environ.get("ROLLING_DIST_TEST_ROOT", "/tmp/rolling_cache_cross_epoch_dist"))


class _SequenceSource:
    def __init__(self, num_steps: int = 12_800):
        self._num_steps = int(num_steps)

    @property
    def num_steps(self) -> int:
        return self._num_steps

    def field_specs(self) -> dict[str, dict]:
        return {"value": {"frame_shape": [1], "dtype": "int64"}}

    def decode_step(self, global_step: int) -> dict[str, np.ndarray]:
        return {"value": np.array([global_step], dtype=np.int64)}

    def episode_of(self, global_step: int) -> tuple[int, int]:
        return (0, int(global_step))


class _DecodedConfig:
    # 12_800 / (8 * 64) = 25 pools，复刻问题现场的 pool 数。
    rolling_num_loaders = 8
    rolling_window_size = 64
    wait_timeout_s = 30.0


def _identity_inputs(slot_sample: dict[str, np.ndarray], global_step: int):
    assert int(slot_sample["__global_step__"][0]) == int(global_step)
    return slot_sample


def _processor(inputs: dict[str, np.ndarray]) -> int:
    return int(inputs["__global_step__"][0])


def main() -> None:
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 4, f"this smoke test requires 4 ranks, got {world_size}"

    if rank == 0:
        shutil.rmtree(ROOT, ignore_errors=True)
        ROOT.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    source = _SequenceSource()
    cache = StepSampleCache(
        source,
        dataset_path=ROOT / "dataset",
        source_config={"kind": "torchrun-cross-epoch"},
        root=ROOT / "cache",
        frames_per_shard=1024,
        cache_build_workers=1,
        write_concurrency=1,
    )
    dataset = RollingShardedDataset(
        source,
        cache,
        _processor,
        step_to_processor_inputs=_identity_inputs,
        decoded_cache_cfg=_DecodedConfig(),
        batch_size=1,
        seed=42,
        shm_root=ROOT / "shm",
    )
    loader = DataLoader(
        dataset,
        batch_size=32,
        num_workers=4,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=True,
    )

    try:
        dist.barrier()
        for epoch in range(3):
            dataset.set_epoch(epoch)
            values = [int(value) for batch in loader for value in batch.tolist()]
            expected_per_rank = source.num_steps // world_size
            assert len(values) == expected_per_rank, (rank, epoch, len(values))
            assert len(set(values)) == expected_per_rank, (rank, epoch)

            gathered = [None for _ in range(world_size)]
            dist.all_gather_object(gathered, values)
            all_values = [value for rank_values in gathered for value in rank_values]
            assert sorted(all_values) == list(range(source.num_steps)), epoch
            assert len(set(all_values)) == source.num_steps, epoch

            dist.barrier()
            if rank == 0:
                num_pools = dataset.roll_reader.pool_batch_plan(epoch)[1]
                assert num_pools == 25
                for pool_id in range(num_pools):
                    generation = dataset.roll_reader._generation(epoch, pool_id, num_pools)
                    for ack_rank in range(world_size):
                        for worker_id in range(4):
                            assert dataset.roll_reader._ack_path(
                                generation,
                                rank=ack_rank,
                                worker_id=worker_id,
                            ).is_file(), (epoch, pool_id, ack_rank, worker_id)
                print(
                    f"torchrun cross-epoch epoch={epoch} passed: "
                    f"global_samples={len(all_values)}",
                    flush=True,
                )
            dist.barrier()
    finally:
        iterator = getattr(loader, "_iterator", None)
        if iterator is not None:
            iterator._shutdown_workers()
        dataset.roll_reader.close()
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
