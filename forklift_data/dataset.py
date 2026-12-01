"""Adapt aligned forklift plans to six-frame Fast-JEPA training clips."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from forklift_data.source_dataset import ForkliftDataset, ForkliftDatasetConfig
from forklift_data.targets import action_dimensions, image_keys

window_offsets = (-1, 0, 1, 2, 3, 4)
plan_steps = 16
future_frames = 4


@dataclass(frozen=True)
class FastForkliftConfig:
    root: Path
    horizon: int = plan_steps
    image_size: int = 128
    future_steps: int = future_frames
    episode_indices: tuple[int, ...] | None = None
    normalization_stats: dict | None = None


class FastForkliftDataset(Dataset):
    """Return six images and the same-frame plans, without episode crossing."""

    def __init__(self, config: FastForkliftConfig):
        if config.horizon != plan_steps or config.future_steps != future_frames:
            raise ValueError(
                "Fast forklift training requires horizon=16 and future_steps=4"
            )
        source_config = ForkliftDatasetConfig(
            root=config.root,
            horizon=config.horizon,
            obs_steps=2,
            future_steps=config.future_steps,
            image_size=config.image_size,
            episode_indices=config.episode_indices,
            normalization_stats=config.normalization_stats,
        )
        self.source = ForkliftDataset(source_config)
        self.root = self.source.root
        self.episodes = self.source.episodes
        self.normalizer = self.source.normalizer
        self.config = replace(
            config,
            root=self.root,
            episode_indices=tuple(self.episodes),
            normalization_stats=self.normalization_payload(),
        )
        self.samples = self.make_sample_indices()
        if not self.samples:
            raise ValueError(f"No complete six-frame windows in {self.root}")
        zero_plan = np.zeros((plan_steps, action_dimensions), dtype=np.float32)
        self.initial_previous_action = self.normalizer.normalize(zero_plan).reshape(-1)

    def make_sample_indices(self) -> list[tuple[int, int]]:
        samples = []
        for episode_id, episode in self.episodes.items():
            start = int(episode["dataset_from_index"])
            end = int(episode["dataset_to_index"])
            samples.extend(
                (row, episode_id) for row in range(start + 1, end - future_frames)
            )
        return samples

    def normalization_payload(self) -> dict:
        return self.source.normalization_payload()

    def close(self) -> None:
        for container, _ in self.source.containers.values():
            container.close()
        self.source.containers.clear()
        self.source.frame_cache.clear()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        current_row, episode_id = self.samples[index]
        episode = self.episodes[episode_id]
        start = int(episode["dataset_from_index"])
        rows = [current_row + offset for offset in window_offsets]
        pixels = torch.stack(
            [self.source.read_image(episode, image_keys[0], row) for row in rows]
        )
        action = self.source.actions[rows].copy().reshape(len(rows), -1)
        previous_action = np.stack(
            [
                self.initial_previous_action
                if row == start
                else self.source.actions[row - 1].reshape(-1)
                for row in rows
            ]
        )
        return {
            "pixels": pixels,
            "action": torch.from_numpy(action),
            "previous_action": torch.from_numpy(previous_action),
        }
