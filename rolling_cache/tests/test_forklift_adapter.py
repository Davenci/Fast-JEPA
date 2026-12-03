"""Exercise decoded-cache round trips, crops and real multiworker epochs."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from rolling_cache.forklift_adapter import (
    CacheBuildOptions,
    RollingOptions,
    build_sample_cache,
    create_evaluation_dataset,
    create_training_dataset,
    validate_pool_budget,
    validate_pool_path,
)
from rolling_cache.forklift_dataset import CropForkliftSample
from rolling_cache.forklift_source import ForkliftSampleSource


@dataclass(frozen=True)
class SyntheticConfig:
    root: Path
    horizon: int = 16
    image_size: int = 128
    future_steps: int = 4
    episode_indices: tuple[int, ...] | None = None
    normalization_stats: dict | None = None


class SyntheticForklift:
    def __init__(self, root: Path):
        self.root = root
        self.config = SyntheticConfig(root)
        self.samples = [(index + 1, 0) for index in range(32)]
        self.episodes = {0: {"dataset_from_index": 0}}

    def __len__(self) -> int:
        return len(self.samples)

    def normalization_payload(self) -> dict:
        return {"kind": "synthetic"}

    def sample_mapping_digest(self) -> str:
        return "deterministic-32-six-frame-clips-v1"

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        pixels = torch.arange(128, dtype=torch.uint8)[None, None, None, :]
        pixels = pixels.expand(6, 3, 128, 128).clone()
        return {
            "pixels": pixels,
            "action": torch.full((6, 112), index, dtype=torch.float32),
            "previous_action": torch.full((6, 112), index - 1, dtype=torch.float32),
        }


def create_synthetic_source(config: SyntheticConfig) -> ForkliftSampleSource:
    return ForkliftSampleSource(SyntheticForklift(config.root))


class ForkliftAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".tmp"
        )
        self.root = Path(self.temporary.name)
        self.raw = SyntheticForklift(self.root / "source")
        factory_patch = patch(
            "rolling_cache.forklift_adapter.create_sample_source", create_synthetic_source
        )
        factory_patch.start()
        self.addCleanup(factory_patch.stop)
        self.cache_options = CacheBuildOptions(
            self.root / "cache", build_workers=1, frames_per_shard=16
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_round_trip_preserves_actions_and_center_crops(self) -> None:
        cache = build_sample_cache(self.raw, self.cache_options)
        reader = cache.build()
        for index in (0, 17, 31):
            expected = self.raw[index]
            actual = reader.get_item(index)
            for key, tensor in expected.items():
                np.testing.assert_array_equal(actual[key], tensor.numpy())
        evaluation = create_evaluation_dataset(self.raw, self.cache_options)
        first = evaluation[17]
        self.assertEqual(first["pixels"].shape, (6, 3, 112, 112))
        torch.testing.assert_close(first["pixels"], self.raw[17]["pixels"][..., 8:120, 8:120])
        torch.testing.assert_close(first["action"], self.raw[17]["action"])

    def test_changed_source_content_selects_a_new_cache(self) -> None:
        before = build_sample_cache(self.raw, self.cache_options)
        metadata = self.raw.root / "meta/info.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text('{"schema":"changed"}')
        after = build_sample_cache(self.raw, self.cache_options)
        self.assertNotEqual(before.cache_dir, after.cache_dir)

    def test_random_crop_is_identical_across_clip_frames(self) -> None:
        item = {key: value.numpy() for key, value in self.raw[0].items()}
        processor = CropForkliftSample(random_crop=True)
        for _ in range(4):
            actual = processor(item)
            for frame in actual["pixels"][1:]:
                torch.testing.assert_close(frame, actual["pixels"][0])

    def test_pool_path_accepts_workspace_and_tmpfs_only(self) -> None:
        validate_pool_path(self.root / "shared_memory")
        validate_pool_path(Path("/dev/shm/fast-jepa-runs/synthetic"))

        with self.assertRaisesRegex(ValueError, "Rolling pool path"):
            validate_pool_path(Path("/tmp/fast-jepa-pool"))

    def test_pool_budget_rejects_oversized_configuration(self) -> None:
        cache = build_sample_cache(self.raw, self.cache_options)
        options = RollingOptions(memory_budget_gib=0.00001)
        with self.assertRaisesRegex(ValueError, "Rolling pools need"):
            validate_pool_budget(cache, options)

    def test_two_workers_three_epochs_without_duplicate_samples(self) -> None:
        options = RollingOptions(
            batch_size=4,
            window_size=8,
            num_loaders=2,
            memory_budget_gib=0.1,
            shm_root=self.root / "shared_memory",
            namespace="three-epoch-test",
            wait_timeout_s=15,
        )
        dataset = create_training_dataset(self.raw, self.cache_options, options)
        loader = DataLoader(
            dataset,
            batch_size=4,
            num_workers=2,
            persistent_workers=True,
            multiprocessing_context="fork",
            prefetch_factor=2,
        )
        try:
            for epoch in range(3):
                dataset.set_epoch(epoch)
                observed = [
                    int(value) for batch in loader for value in batch["action"][:, 0, 0].tolist()
                ]
                self.assertEqual(sorted(observed), list(range(32)))
        finally:
            dataset.close()
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()


if __name__ == "__main__":
    unittest.main()
