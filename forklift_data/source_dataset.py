"""Read raw aligned vehicle and fork trajectories from LeRobot v3 recordings."""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from forklift_data.normalization import (
    ForkliftMinMaxNormalizer,
    create_dataset_normalization,
)
from forklift_data.targets import (
    image_keys,
    pack_targets,
    validate_target_specification,
)

frame_columns = (
    "episode_index",
    "frame_index",
    "index",
    "timestamp",
    "robot_pose_in_current",
    "fork_joint_trajectory",
    "fork_joint_action",
)
max_open_video_containers = 16
frame_cache_size = 64


@dataclass(frozen=True)
class ForkliftDatasetConfig:
    root: Path
    horizon: int
    obs_steps: int = 2
    future_steps: int = 4
    image_size: int = 128
    episode_indices: tuple[int, ...] | None = None
    normalization_stats: dict | None = None


def initialize_forklift_worker(worker_id: int) -> None:
    """Limit CPU thread fan-out inside a video decoding worker."""
    del worker_id
    torch.set_num_threads(1)


class ForkliftDataset(Dataset):
    """Return one image history and the current row's normalized trajectory."""

    def __init__(self, config: ForkliftDatasetConfig):
        if config.obs_steps <= 0 or config.horizon <= 0 or config.future_steps <= 0:
            raise ValueError("obs_steps, horizon and future_steps must be positive")
        if config.image_size <= 0:
            raise ValueError("image_size must be positive")
        self.root = Path(config.root).resolve()
        self.obs_steps = config.obs_steps
        self.horizon = config.horizon
        self.future_steps = config.future_steps
        self.image_size = config.image_size
        self.selected_episode_indices = config.episode_indices
        if config.normalization_stats is not None:
            validate_target_specification(config.normalization_stats, self.horizon)
        self.episodes = self.load_episodes()
        self.load_frames(config.normalization_stats)
        self.actions = self.normalizer.normalize(self.raw_actions)
        self.action_min = self.normalizer.minimum
        self.action_max = self.normalizer.maximum
        self.action_range = self.normalizer.range
        self.containers = OrderedDict()
        self.frame_cache = OrderedDict()
        self.samples = self.make_sample_indices()
        if not self.samples:
            raise ValueError(f"No valid windows in selected episodes of {self.root}")

    def load_episodes(self) -> dict[int, dict]:
        info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        if info["codebase_version"] != "v3.0":
            raise ValueError("Forklift adapter requires LeRobot codebase_version v3.0")
        self.fps = float(info["fps"])
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Dataset fps must be finite and positive")
        expected = {
            "undistorted_image": ("video", [480, 640, 3]),
            "fork_joint_action": ("float64", [3]),
        }
        for key, specification in expected.items():
            feature = info["features"][key]
            if (feature["dtype"], feature["shape"]) != specification:
                raise ValueError(f"Unexpected forklift feature specification: {key}")
        self.native_steps = self.read_native_steps(info["features"])
        if self.horizon > self.native_steps:
            raise ValueError(
                f"horizon={self.horizon} exceeds stored trajectory length {self.native_steps}"
            )
        records = self.read_episode_records()
        episodes = {int(record["episode_index"]): record for record in records}
        if len(episodes) != len(records):
            raise ValueError("Episode metadata contains duplicate episode indices")
        if self.selected_episode_indices is None:
            return episodes
        selected = tuple(self.selected_episode_indices)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("episode_indices must be nonempty and unique")
        missing = sorted(set(selected) - episodes.keys())
        if missing:
            raise ValueError(f"Episode indices not found in dataset: {missing}")
        return {episode_id: episodes[episode_id] for episode_id in selected}

    @staticmethod
    def read_native_steps(features: dict) -> int:
        vehicle = features["robot_pose_in_current"]
        fork = features["fork_joint_trajectory"]
        vehicle_shape, fork_shape = vehicle["shape"], fork["shape"]
        if (
            vehicle["dtype"] != "float32"
            or fork["dtype"] != "float32"
            or len(vehicle_shape) != 2
            or len(fork_shape) != 2
            or vehicle_shape[1] != 4
            or fork_shape != [vehicle_shape[0], 3]
            or type(vehicle_shape[0]) is not int
            or vehicle_shape[0] <= 0
        ):
            raise ValueError(
                "Expected aligned float32 trajectories [steps, 4] and [steps, 3]"
            )
        return vehicle_shape[0]

    def read_episode_records(self) -> list[dict]:
        paths = sorted((self.root / "meta/episodes").glob("chunk-*/*.parquet"))
        if not paths:
            raise FileNotFoundError(
                f"No episode metadata in {self.root / 'meta/episodes'}"
            )
        columns = ["episode_index", "length", "dataset_from_index", "dataset_to_index"]
        columns.extend(
            f"videos/{key}/{suffix}"
            for key in image_keys
            for suffix in (
                "chunk_index",
                "file_index",
                "from_timestamp",
                "to_timestamp",
            )
        )
        return [
            row
            for path in paths
            for row in pq.read_table(path, columns=columns).to_pylist()
        ]

    def load_frames(self, statistics: dict | None) -> None:
        paths = sorted((self.root / "data").glob("chunk-*/*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No parquet data under {self.root / 'data'}")
        tables = [pq.read_table(path, columns=list(frame_columns)) for path in paths]
        table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
        self.episode_ids = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
        self.frame_indices = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
        self.indices = np.asarray(table["index"].to_numpy(), dtype=np.int64)
        self.timestamps = np.asarray(table["timestamp"].to_numpy(), dtype=np.float64)
        vehicle_trajectories = self.read_array(
            table, "robot_pose_in_current", (self.native_steps, 4)
        )
        if statistics is None:
            statistics = create_dataset_normalization(
                self.root, vehicle_trajectories, self.horizon
            )
        self.normalizer = ForkliftMinMaxNormalizer(statistics)
        self.raw_trajectories = vehicle_trajectories[:, : self.horizon].copy()
        self.raw_fork_trajectories = self.read_array(
            table, "fork_joint_trajectory", (self.native_steps, 3)
        )[:, : self.horizon].copy()
        self.raw_fork_actions = self.read_array(table, "fork_joint_action", (3,))
        if not np.array_equal(self.raw_fork_trajectories[:, 0], self.raw_fork_actions):
            raise ValueError(
                "fork_joint_trajectory first point differs from fork_joint_action"
            )
        self.raw_actions = pack_targets(
            self.raw_trajectories, self.raw_fork_trajectories
        )
        if not np.isfinite(self.timestamps).all():
            raise ValueError("Forklift timestamps contain non-finite values")
        self.validate_frame_alignment()

    @staticmethod
    def read_array(table: pa.Table, name: str, shape: tuple[int, ...]) -> np.ndarray:
        values = table[name].combine_chunks()
        while isinstance(values, pa.ExtensionArray):
            values = values.storage
        for width in shape:
            if values.null_count or not np.all(
                np.diff(values.offsets.to_numpy()) == width
            ):
                raise ValueError(f"Unexpected array shape or null value in {name}")
            values = values.values
        if values.null_count:
            raise ValueError(f"Null numeric value in {name}")
        result = np.asarray(values.to_numpy(), dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError(f"Non-finite numeric value in {name}")
        return result.reshape(len(table), *shape)

    def validate_frame_alignment(self) -> None:
        if not np.array_equal(self.indices, np.arange(len(self.indices))):
            raise ValueError(
                "Forklift global data indices must be contiguous from zero"
            )
        for episode_id, episode in self.episodes.items():
            start = int(episode["dataset_from_index"])
            end = int(episode["dataset_to_index"])
            length = int(episode["length"])
            if start < 0 or end - start != length or end > len(self.indices):
                raise ValueError(f"Invalid data range for episode {episode_id}")
            if not np.all(self.episode_ids[start:end] == episode_id):
                raise ValueError(f"Episode data range is misaligned for {episode_id}")
            if not np.array_equal(self.frame_indices[start:end], np.arange(length)):
                raise ValueError(
                    f"Frame indices are misaligned for episode {episode_id}"
                )

    def make_sample_indices(self) -> list[tuple[int, int]]:
        samples = []
        for episode_id, episode in self.episodes.items():
            start = int(episode["dataset_from_index"])
            end = int(episode["dataset_to_index"])
            samples.extend(
                (row, episode_id) for row in range(start, end - self.future_steps)
            )
        return samples

    def normalization_payload(self) -> dict:
        return self.normalizer.payload

    def read_image(self, episode: dict, image_key: str, row: int) -> torch.Tensor:
        from PIL import Image

        prefix = f"videos/{image_key}"
        chunk = int(episode[f"{prefix}/chunk_index"])
        file_index = int(episode[f"{prefix}/file_index"])
        path = (
            self.root
            / "videos"
            / image_key
            / f"chunk-{chunk:03d}"
            / f"file-{file_index:03d}.mp4"
        )
        timestamp = float(episode[f"{prefix}/from_timestamp"]) + float(
            self.timestamps[row]
        )
        cache_key = (str(path), round(timestamp * self.fps))
        if cache_key in self.frame_cache:
            self.frame_cache.move_to_end(cache_key)
            return self.frame_cache[cache_key]
        container, stream = self.get_video_stream(path)
        container.seek(
            int(timestamp / float(stream.time_base)), stream=stream, backward=True
        )
        selected = None
        for frame in container.decode(stream):
            if (
                frame.pts is not None
                and float(frame.pts * stream.time_base) >= timestamp - 1e-5
            ):
                selected = frame
                break
        if selected is None:
            raise RuntimeError(f"No video frame at {timestamp:.3f}s in {path}")
        image = selected.to_ndarray(format="rgb24")
        resized = Image.fromarray(image).resize(
            (self.image_size, self.image_size),
            resample=Image.Resampling.BILINEAR,
        )
        tensor = torch.from_numpy(np.moveaxis(np.asarray(resized), -1, 0).copy())
        self.frame_cache[cache_key] = tensor
        if len(self.frame_cache) > frame_cache_size:
            self.frame_cache.popitem(last=False)
        return tensor

    def get_video_stream(self, path: Path):
        container_key = str(path)
        if container_key not in self.containers:
            try:
                import av
            except ImportError as error:
                raise RuntimeError(
                    "Install the project PyAV dependency to decode video"
                ) from error
            container = av.open(container_key)
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            stream.codec_context.thread_type = "NONE"
            self.containers[container_key] = (container, stream)
            if len(self.containers) > max_open_video_containers:
                _, (old_container, _) = self.containers.popitem(last=False)
                old_container.close()
        else:
            self.containers.move_to_end(container_key)
        return self.containers[container_key]

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["containers"] = OrderedDict()
        state["frame_cache"] = OrderedDict()
        return state

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        current_row, episode_id = self.samples[index]
        episode = self.episodes[episode_id]
        start = int(episode["dataset_from_index"])
        rows = [
            max(start, current_row - offset)
            for offset in range(self.obs_steps - 1, -1, -1)
        ]
        observation = {
            key: torch.stack([self.read_image(episode, key, row) for row in rows])
            for key in image_keys
        }
        future_row = current_row + self.future_steps
        future = {key: self.read_image(episode, key, future_row) for key in image_keys}
        action = torch.from_numpy(self.actions[current_row].copy())
        return {"obs": observation, "action": action, "future_obs": future}
