"""Persist dataset MinMax statistics and apply the same formulas as main."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from forklift_data.targets import (
    action_dimensions,
    target_names,
    target_specification,
    validate_target_specification,
)


def create_dataset_normalization(
    root: Path, vehicle_trajectories: np.ndarray, horizon: int
) -> dict:
    path = root / "meta/stats.json"
    content = path.read_bytes()
    fork = json.loads(content)["fork_joint_action"]
    if vehicle_trajectories.ndim != 3 or vehicle_trajectories.shape[-1] != 4:
        raise ValueError("Vehicle statistics require [frames, native_steps, 4]")
    if not np.isfinite(vehicle_trajectories).all():
        raise ValueError("Vehicle statistics contain non-finite values")
    minimum = np.concatenate(
        (vehicle_trajectories.min(axis=(0, 1)), np.asarray(fork["min"], np.float32))
    ).astype(np.float32)
    maximum = np.concatenate(
        (vehicle_trajectories.max(axis=(0, 1)), np.asarray(fork["max"], np.float32))
    ).astype(np.float32)
    scale = maximum - minimum
    scale[scale == 0] = 1.0
    payload = {
        **target_specification(horizon),
        "normalization_formula": "2 * (raw - min) / range - 1",
        "unnormalization_formula": "(normalized + 1) / 2 * range + min",
        "constant_dimension_range": 1.0,
        "statistics_sources": {
            "robot_pose_in_current": "all_source_frames_and_native_trajectory_points",
            "fork_joint_action": "meta/stats.json:fork_joint_action.min/max",
            "stats_file_sha256": hashlib.sha256(content).hexdigest(),
            "vehicle_frame_count": int(vehicle_trajectories.shape[0]),
            "vehicle_native_steps": int(vehicle_trajectories.shape[1]),
        },
        "features": {
            "action": {
                "names": list(target_names),
                "min": minimum.tolist(),
                "max": maximum.tolist(),
                "range": scale.tolist(),
            }
        },
    }
    ForkliftMinMaxNormalizer(payload)
    return payload


class ForkliftMinMaxNormalizer:
    """Normalize each component across all trajectory points, without clipping."""

    def __init__(self, payload: dict):
        horizon = payload["model_target_shape"][0]
        validate_target_specification(payload, horizon)
        feature = payload["features"]["action"]
        if feature["names"] != list(target_names):
            raise ValueError("Action statistics have a different component order")
        self.minimum = np.asarray(feature["min"], dtype=np.float32)
        self.maximum = np.asarray(feature["max"], dtype=np.float32)
        self.range = np.asarray(feature["range"], dtype=np.float32)
        for values in (self.minimum, self.maximum, self.range):
            if values.shape != (action_dimensions,) or not np.isfinite(values).all():
                raise ValueError("Action statistics must contain seven finite values")
        expected_range = self.maximum - self.minimum
        if np.any(expected_range < 0):
            raise ValueError("Action statistics have max below min")
        expected_range[expected_range == 0] = 1.0
        if not np.array_equal(self.range, expected_range):
            raise ValueError("Action range differs from main MinMax semantics")
        self.payload = deepcopy(payload)

    def normalize(self, targets: np.ndarray) -> np.ndarray:
        targets = np.asarray(targets, dtype=np.float32)
        if targets.shape[-1] != action_dimensions:
            raise ValueError("Normalization requires seven target components")
        return (targets - self.minimum) / self.range * 2.0 - 1.0

    def unnormalize(self, targets: np.ndarray) -> np.ndarray:
        targets = np.asarray(targets, dtype=np.float32)
        if targets.shape[-1] != action_dimensions:
            raise ValueError("Unnormalization requires seven target components")
        return (targets + 1.0) / 2.0 * self.range + self.minimum
