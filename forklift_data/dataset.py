"""Adapt one current forklift image and its plan to the unchanged Fast-JEPA slots."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from forklift_data.source_dataset import ForkliftDataset, ForkliftDatasetConfig
from forklift_data.targets import action_dimensions, image_keys

window_offsets = (0, 0, 0, 0, 0, 0)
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
    """Repeat the current image, current target and causal previous plan in each slot."""

    def __init__(self, config: FastForkliftConfig):
        if config.horizon != plan_steps or config.future_steps != future_frames:
            raise ValueError(
                "Fast forklift training requires horizon=16 and future_steps=4"
            )
        source_config = ForkliftDatasetConfig(
            root=config.root,
            horizon=config.horizon,
            obs_steps=1,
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
            raise ValueError(f"No current-frame samples in {self.root}")
        zero_plan = np.zeros((plan_steps, action_dimensions), dtype=np.float32)
        self.initial_previous_action = self.normalizer.normalize(zero_plan).reshape(-1)

    def make_sample_indices(self) -> list[tuple[int, int]]:
        samples = []
        for episode_id, episode in self.episodes.items():
            start = int(episode["dataset_from_index"])
            end = int(episode["dataset_to_index"])
            samples.extend((row, episode_id) for row in range(start, end))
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
        image = self.source.read_image(episode, image_keys[0], current_row)
        targets = self.source.actions[current_row].copy()
        previous = (
            self.initial_previous_action
            if current_row == start
            else self.source.actions[current_row - 1].reshape(-1)
        )
        slots = len(window_offsets)
        return {
            "pixels": image.unsqueeze(0).repeat(slots, 1, 1, 1),
            "targets": torch.from_numpy(targets),
            "action": torch.from_numpy(targets.reshape(1, -1).repeat(slots, axis=0)),
            "previous_action": torch.from_numpy(
                previous.reshape(1, -1).repeat(slots, axis=0)
            ),
        }
