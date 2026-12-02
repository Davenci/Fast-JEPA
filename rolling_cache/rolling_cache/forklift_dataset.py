"""Convert decoded forklift clips and expose deterministic holdout samples."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from rolling_cache import DiskDecodedCacheReader
from rolling_cache.ipc import configure_linux_abstract_sockets


class CropForkliftSample:
    def __init__(self, random_crop: bool):
        self.random_crop = random_crop

    def __call__(self, item: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        images = item["pixels"]
        if images.ndim != 4 or images.shape[-3:] != (3, 128, 128):
            raise ValueError(f"Expected uint8 [time,3,128,128] images, got {images.shape}")
        if images.dtype != np.uint8:
            raise TypeError("Image normalization must happen after the GPU transfer")
        if self.random_crop:
            top, left = torch.randint(17, (2,)).tolist()
        else:
            top, left = 8, 8
        images = images[..., top : top + 112, left : left + 112].copy()
        return {
            "pixels": torch.from_numpy(images),
            "action": torch.from_numpy(item["action"].copy()),
            "previous_action": torch.from_numpy(item["previous_action"].copy()),
        }


def sample_inputs(item: dict[str, np.ndarray], global_step: int) -> dict[str, np.ndarray]:
    if int(item["__global_step__"][0]) != global_step:
        raise ValueError("Rolling cache sample index differs from its global step")
    return item


class CachedForkliftDataset(Dataset):
    def __init__(self, reader: DiskDecodedCacheReader):
        self.cache_dir = Path(reader.cache_dir)
        self.reader = reader
        self.num_samples = reader.num_frames
        self.processor = CropForkliftSample(random_crop=False)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.processor(self.reader.get_item(index))

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["reader"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        configure_linux_abstract_sockets()
        self.__dict__.update(state)
        self.reader = DiskDecodedCacheReader.from_cache(self.cache_dir, open_shard_cache_size=2)
