"""Join aligned vehicle and fork trajectories without changing their values."""

from __future__ import annotations

import numpy as np

trajectory_dimensions = 4
fork_dimensions = 3
action_dimensions = trajectory_dimensions + fork_dimensions
image_keys = ("undistorted_image",)
pose_names = ("x", "y", "sin_yaw", "cos_yaw")
fork_names = ("mast_tilt", "lift", "sideshift")
target_names = tuple(f"robot_pose_in_current.{name}" for name in pose_names) + tuple(
    f"fork_joint_action.{name}" for name in fork_names
)


def pack_targets(trajectory: np.ndarray, fork_trajectory: np.ndarray) -> np.ndarray:
    trajectory = np.asarray(trajectory, dtype=np.float32)
    fork_trajectory = np.asarray(fork_trajectory, dtype=np.float32)
    if trajectory.ndim < 2 or trajectory.shape[-1] != trajectory_dimensions:
        raise ValueError("robot_pose_in_current must end with shape [horizon, 4]")
    if fork_trajectory.shape != (*trajectory.shape[:-1], fork_dimensions):
        raise ValueError("Fork trajectory must have matching horizon and 3 components")
    if not np.isfinite(trajectory).all() or not np.isfinite(fork_trajectory).all():
        raise ValueError("Forklift targets must contain finite values")
    return np.concatenate((trajectory, fork_trajectory), axis=-1)


def unpack_targets(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    targets = np.asarray(targets)
    if targets.ndim < 2 or targets.shape[-1] != action_dimensions:
        raise ValueError("Forklift targets must end with shape [horizon, 7]")
    return targets[..., :trajectory_dimensions], targets[..., trajectory_dimensions:]


def target_specification(horizon: int) -> dict:
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    return {
        "schema_version": 4,
        "target_transform": "minmax_minus1_plus1",
        "statistics_scope": "source_dataset",
        "model_target_shape": [horizon, action_dimensions],
        "trajectory_key": "robot_pose_in_current",
        "trajectory_shape": [horizon, trajectory_dimensions],
        "trajectory_components": list(pose_names),
        "fork_action_key": "fork_joint_action",
        "fork_sequence_key": "fork_joint_trajectory",
        "fork_sequence_shape": [horizon, fork_dimensions],
        "fork_action_components": list(fork_names),
        "target_names": list(target_names),
        "observation_images": list(image_keys),
        "observation_state": [],
        "observation_frame": "current_only_repeated_six_model_slots",
        "actor_history": "same_episode_previous_plan_repeated_all_slots",
        "actor_goal": "current_image_alias_without_future_visual_input",
        "supervision": "current_plan_repeated_all_model_slots",
        "image_pixel_mapping": "uint8_to_float32_div255_mul2_minus1",
        "target_alignment": "slot_zero_is_current_frame_in_both_sequences",
    }


def validate_target_specification(payload: dict, horizon: int) -> None:
    for key, expected in target_specification(horizon).items():
        if payload.get(key) != expected:
            raise ValueError(f"Forklift target contract differs in {key}")
