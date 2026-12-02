"""Decode the unchanged Actor's flat action block into vehicle and fork plans."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from forklift_data import ForkliftMinMaxNormalizer, unpack_targets


def load_forklift_model(run_dir: Path, weights: Path, device: str = "cuda:0"):
    configuration = json.loads((run_dir / "config.json").read_text())
    model = hydra.utils.instantiate(OmegaConf.create(configuration))
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True), strict=True
    )
    model.to(device).eval()
    payload = json.loads((run_dir / "normalization_stats.json").read_text())
    return model, ForkliftMinMaxNormalizer(payload)


def current_image_inputs(batch: dict, device: torch.device) -> dict:
    pixels = batch["pixels"]
    previous = batch["previous_action"]
    if pixels.dtype != torch.uint8 or pixels.shape[1:] != (6, 3, 112, 112):
        raise ValueError("Expected repeated current uint8 image [batch,6,3,112,112]")
    if not torch.equal(pixels, pixels[:, :1].expand_as(pixels)):
        raise ValueError("All image slots must contain the same current observation")
    if previous.shape != (pixels.shape[0], 6, 112):
        raise ValueError("Expected repeated previous plan [batch,6,112]")
    if not torch.equal(previous, previous[:, :1].expand_as(previous)):
        raise ValueError("All previous plan slots must contain the same causal plan")
    pixels = pixels.to(device, non_blocking=True).float().div_(255).mul_(2).sub_(1)
    return {
        "pixels": pixels[:, :2],
        "goal": pixels[:, :1],
        "action": previous[:, :2].to(device, non_blocking=True),
    }


@torch.inference_mode()
def predict_forklift(model, batch: dict, normalizer: ForkliftMinMaxNormalizer) -> dict:
    device = next(model.parameters()).device
    information = current_image_inputs(batch, device)
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        normalized = (
            model.get_action(information, horizon=1)[:, 0].float().cpu().numpy()
        )
    normalized = normalized.reshape(-1, 16, 7)
    raw = normalizer.unnormalize(normalized)
    vehicle, fork = unpack_targets(raw)
    return {
        "normalized": normalized,
        "robot_pose_in_current": vehicle,
        "fork_joint_trajectory": fork,
        "targets": raw,
    }


def target_arrays(batch: dict, normalizer: ForkliftMinMaxNormalizer) -> tuple:
    normalized = batch["action"][:, 0].cpu().numpy().reshape(-1, 16, 7)
    return normalized, normalizer.unnormalize(normalized)


def prediction_errors(prediction: dict, target: tuple) -> tuple[np.ndarray, float, int]:
    normalized, raw = target
    errors = np.abs(prediction["targets"] - raw).sum(axis=(0, 1))
    squared_error = float(np.square(prediction["normalized"] - normalized).sum())
    return errors, squared_error, int(raw.shape[0])
