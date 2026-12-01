"""Check plan ordering, causal previous plans and complete-episode clips."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import torch

import forklift_data.dataset as dataset_module
from forklift_data import FastForkliftConfig, FastForkliftDataset
from forklift_data.normalization import ForkliftMinMaxNormalizer
from forklift_data.source_dataset import ForkliftDataset
from forklift_data.targets import (
    pack_targets,
    target_names,
    target_specification,
    unpack_targets,
)


def normalization_payload() -> dict:
    return {
        **target_specification(16),
        "features": {
            "action": {
                "names": list(target_names),
                "min": [-1.0] * 7,
                "max": [3.0] * 7,
                "range": [4.0] * 7,
            }
        },
    }


class ExampleSource:
    def __init__(self, config):
        self.root = Path(config.root).resolve()
        self.normalizer = ForkliftMinMaxNormalizer(normalization_payload())
        self.episodes = {
            10: {"dataset_from_index": 0, "dataset_to_index": 7, "length": 7},
            20: {"dataset_from_index": 7, "dataset_to_index": 14, "length": 7},
        }
        if config.episode_indices is not None:
            self.episodes = {key: self.episodes[key] for key in config.episode_indices}
        self.raw_actions = np.arange(14 * 16 * 7, dtype=np.float32).reshape(14, 16, 7)
        self.actions = self.normalizer.normalize(self.raw_actions)
        self.image_size = config.image_size

    def normalization_payload(self):
        return self.normalizer.payload

    def read_image(self, episode, image_key, row):
        assert episode["dataset_from_index"] <= row < episode["dataset_to_index"]
        assert image_key == "undistorted_image"
        return torch.full((3, self.image_size, self.image_size), row, dtype=torch.uint8)


class ForkliftDataTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        source_patch = patch.object(dataset_module, "ForkliftDataset", ExampleSource)
        source_patch.start()
        self.addCleanup(source_patch.stop)

    def test_target_order_and_inverse_scaling(self):
        vehicle = np.arange(64, dtype=np.float32).reshape(16, 4)
        fork = np.arange(48, dtype=np.float32).reshape(16, 3) + 100
        targets = pack_targets(vehicle, fork)
        unpacked_vehicle, unpacked_fork = unpack_targets(targets)
        np.testing.assert_array_equal(targets[:, :4], vehicle)
        np.testing.assert_array_equal(targets[:, 4:], fork)
        np.testing.assert_array_equal(unpacked_vehicle, vehicle)
        np.testing.assert_array_equal(unpacked_fork, fork)
        normalizer = ForkliftMinMaxNormalizer(normalization_payload())
        restored = normalizer.unnormalize(normalizer.normalize(targets))
        np.testing.assert_allclose(restored, targets)
        zeros = np.zeros((16, 7), dtype=np.float32)
        expected = np.full((16, 7), -0.5)
        np.testing.assert_array_equal(normalizer.normalize(zeros), expected)

    def test_complete_clip_and_causal_previous_actions(self):
        dataset = FastForkliftDataset(FastForkliftConfig(root=self.root))
        self.assertEqual(dataset.samples, [(1, 10), (2, 10), (8, 20), (9, 20)])
        self.assertEqual(dataset.config.root, self.root.resolve())
        self.assertEqual(dataset.config.episode_indices, (10, 20))
        self.assertEqual(
            dataset.config.normalization_stats, dataset.normalization_payload()
        )
        for index, (current, episode_id) in enumerate(dataset.samples):
            sample = dataset[index]
            rows = np.arange(current - 1, current + 5)
            self.assertEqual(sample["pixels"].shape, (6, 3, 128, 128))
            self.assertEqual(sample["pixels"].dtype, torch.uint8)
            np.testing.assert_array_equal(sample["pixels"][:, 0, 0, 0].numpy(), rows)
            for key in ("action", "previous_action"):
                self.assertEqual(sample[key].shape, (6, 112))
                self.assertEqual(sample[key].dtype, torch.float32)
            np.testing.assert_array_equal(
                sample["action"].numpy(), dataset.source.actions[rows].reshape(6, 112)
            )
            np.testing.assert_array_equal(
                sample["previous_action"][1:].numpy(), sample["action"][:-1].numpy()
            )
            start = dataset.episodes[episode_id]["dataset_from_index"]
            expected = (
                dataset.initial_previous_action
                if rows[0] == start
                else dataset.source.actions[rows[0] - 1].reshape(-1)
            )
            np.testing.assert_array_equal(
                sample["previous_action"][0].numpy(), expected
            )
        np.testing.assert_array_equal(dataset[2]["previous_action"][0].numpy(), -0.5)

    def test_episode_selection_changes_mapping(self):
        complete = FastForkliftDataset(FastForkliftConfig(root=self.root))
        selected = FastForkliftDataset(
            FastForkliftConfig(root=self.root, episode_indices=(20,))
        )
        self.assertEqual(selected.samples, [(8, 20), (9, 20)])
        self.assertNotEqual(selected.samples, complete.samples)

    def test_reject_changed_plan_or_clip_contract(self):
        for options in ({"horizon": 8}, {"future_steps": 2}):
            with self.subTest(options=options):
                with self.assertRaisesRegex(
                    ValueError, "horizon=16 and future_steps=4"
                ):
                    FastForkliftDataset(FastForkliftConfig(root=self.root, **options))


def trajectory_tables(rows: list) -> tuple[pa.Table, pa.Table]:
    from datasets.features import Array2D

    extension_type = Array2D(shape=(16, 4), dtype="float32")()
    storage = pa.array(rows, type=extension_type.storage_type)
    extension = pa.ExtensionArray.from_storage(extension_type, storage)
    return pa.table({"trajectory": storage}), pa.table({"trajectory": extension})


class ArrowArrayTests(unittest.TestCase):
    def test_extension_and_native_lists_produce_identical_float32(self):
        expected = np.arange(128, dtype=np.float32).reshape(2, 16, 4)
        plain, extension = trajectory_tables(expected.tolist())
        self.assertIsInstance(
            extension["trajectory"].combine_chunks(), pa.ExtensionArray
        )
        for table in (plain, extension):
            actual = ForkliftDataset.read_array(table, "trajectory", (16, 4))
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(actual.shape, (2, 16, 4))
            np.testing.assert_array_equal(actual, expected)

    def test_extension_and_native_lists_keep_validation(self):
        valid = np.arange(128, dtype=np.float32).reshape(2, 16, 4).tolist()
        short_row = [valid[0][:-1], valid[1]]
        null_row = [None, valid[1]]
        null_value = [[*valid[0][:-1], [None, 1.0, 2.0, 3.0]], valid[1]]
        nonfinite = [[*valid[0][:-1], [float("nan"), 1.0, 2.0, 3.0]], valid[1]]
        cases = (
            (short_row, "Unexpected array shape"),
            (null_row, "null"),
            (null_value, "Null numeric"),
            (nonfinite, "Non-finite"),
        )
        for rows, message in cases:
            for table in trajectory_tables(rows):
                with self.assertRaisesRegex(ValueError, message):
                    ForkliftDataset.read_array(table, "trajectory", (16, 4))


if __name__ == "__main__":
    # Run isolated data-contract tests without an additional test dependency.
    unittest.main()
