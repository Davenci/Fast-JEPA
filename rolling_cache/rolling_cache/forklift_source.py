"""Expose complete forklift training clips to the decoded-cache tool."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from rolling_cache import SampleSource

if TYPE_CHECKING:
    from forklift_data import FastForkliftDataset


def dataset_mapping_digest(dataset: FastForkliftDataset) -> str:
    mapping = {
        "schema": "fast_jepa_forklift_current_image_plan_clip_v2",
        "root": str(dataset.root),
        "samples": dataset.samples,
        "window_offsets": [0, 0, 0, 0, 0, 0],
        "horizon": dataset.config.horizon,
        "future_steps": dataset.config.future_steps,
        "image_size": dataset.config.image_size,
        "episode_indices": list(dataset.episodes),
        "normalization": dataset.normalization_payload(),
    }
    return hashlib.sha256(
        json.dumps(mapping, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def source_content_digest(dataset: FastForkliftDataset) -> str:
    files = []
    for pattern in (
        "meta/info.json",
        "meta/stats.json",
        "meta/episodes/chunk-*/*.parquet",
        "data/chunk-*/*.parquet",
        "videos/undistorted_image/chunk-*/*.mp4",
    ):
        for path in sorted(dataset.root.glob(pattern)):
            status = path.stat()
            files.append(
                (
                    str(path.relative_to(dataset.root)),
                    status.st_size,
                    status.st_mtime_ns,
                )
            )
    payload = {
        "mapping": dataset_mapping_digest(dataset),
        "source_files": files,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class ForkliftSampleSource(SampleSource):
    def __init__(self, dataset: FastForkliftDataset):
        self.dataset = dataset
        self.config = replace(
            dataset.config,
            normalization_stats=dataset.normalization_payload(),
            episode_indices=tuple(dataset.episodes),
        )
        self.mapping_digest = source_content_digest(dataset)
        self.first_item = self.decode_item(0)
        self.specifications = {
            key: {"frame_shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in self.first_item.items()
        }

    @property
    def num_steps(self) -> int:
        return len(self.dataset)

    def field_specs(self) -> dict[str, dict]:
        return self.specifications

    def sample_mapping_digest(self) -> str:
        return self.mapping_digest

    def episode_of(self, global_step: int) -> tuple[int, int]:
        row, episode_id = self.dataset.samples[global_step]
        start = int(self.dataset.episodes[episode_id]["dataset_from_index"])
        return int(episode_id), int(row - start)

    def decode_item(self, global_step: int) -> dict[str, np.ndarray]:
        item = self.dataset[global_step]
        result = {
            key: np.ascontiguousarray(item[key].numpy())
            for key in ("pixels", "action", "previous_action")
        }
        if result["pixels"].dtype != np.uint8:
            raise TypeError("Decoded forklift images must be uint8")
        if any(result[key].dtype != np.float32 for key in ("action", "previous_action")):
            raise TypeError("Forklift actions must be float32")
        return result

    def decode_step(self, global_step: int, *, fields=None) -> dict[str, np.ndarray]:
        item = self.first_item if global_step == 0 else self.decode_item(global_step)
        if fields is None:
            return item
        return {key: item[key] for key in fields}


def create_sample_source(config) -> ForkliftSampleSource:
    from forklift_data import FastForkliftDataset

    return ForkliftSampleSource(FastForkliftDataset(config))
