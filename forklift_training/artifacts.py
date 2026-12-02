from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

from omegaconf import OmegaConf

from forklift_data.targets import target_names
from forklift_training.configuration import RunOptions


def write_forklift_artifacts(options: RunOptions, cfg, training, evaluation) -> None:
    output = options.output.resolve()
    payload = training.normalization_payload()
    (output / "normalization_stats.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output / "config.json").write_text(
        json.dumps(OmegaConf.to_container(cfg.model, resolve=True), indent=2) + "\n"
    )
    path = output / "run_metadata.json"
    metadata = json.loads(path.read_text())
    mlflow_enabled = os.environ.get("MLFLOW_ENABLE", "0") == "1"
    metadata.update(
        {
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(options).items()
            },
            "dataset": str(options.dataset.resolve()),
            "training_episodes": len(training.episodes),
            "evaluation_episodes": len(evaluation.episodes),
            "training_clips": len(training),
            "evaluation_clips": len(evaluation),
            "episode_split": str(output / "episode_split.json"),
            "target_names": list(target_names),
            "target_shape": [16, 7],
            "target_flatten_order": "point_major",
            "observation_offsets": [0, 0, 0, 0, 0, 0],
            "observation_contract": "current_image_repeated_with_true_previous_plan",
            "training_labels": "current_16_point_plan_repeated_in_all_slots",
            "previous_action_contract": "previous_source_row_with_raw_zero_at_episode_start",
            "distributed": {
                "world_size": options.devices,
                "per_device_batch_size": options.batch_size,
                "global_batch_size": options.batch_size * options.devices,
                "validation_sampling": "distributed_sampler_pads_to_equal_rank_lengths",
            },
            "image_preprocessing": "decode_resize128_crop112_uint8_to_minus1_plus1",
            "normalization": "saved_dataset_minmax_without_clipping",
            "action_semantics": "full_16_point_high_level_plan_at_each_observation",
            "rolling_memory": "file_backed_mmap_inside_authorized_workspace",
            "external_logging": mlflow_enabled,
            "logging_backend": "mlflow" if mlflow_enabled else None,
            "mlflow_experiment_name": (
                os.environ.get("MLFLOW_EXPERIMENT_NAME") if mlflow_enabled else None
            ),
        }
    )
    path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def record_run_failure(run_dir: Path, error: BaseException) -> None:
    path = run_dir / "run_metadata.json"
    metadata = json.loads(path.read_text())
    metadata.update(status="failed", failure_type=type(error).__name__)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
