from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forklift_training.configuration import RunOptions


def required_mlflow_environment() -> dict[str, str]:
    names = (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
        "MLFLOW_EXPERIMENT_NAME",
    )
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise RuntimeError(
            "MLflow is enabled but required environment variables are missing: "
            + ", ".join(missing)
        )
    return {name: os.environ[name] for name in names}


def create_mlflow_logger(options: RunOptions):
    enabled = os.environ.get("MLFLOW_ENABLE", "0")
    if enabled == "0":
        return None
    if enabled != "1":
        raise ValueError("MLFLOW_ENABLE must be exactly 0 or 1")
    settings = required_mlflow_environment()
    from lightning.pytorch.loggers import MLFlowLogger

    logger = MLFlowLogger(
        experiment_name=settings["MLFLOW_EXPERIMENT_NAME"],
        run_name=options.output.name,
        tracking_uri=settings["MLFLOW_TRACKING_URI"],
        log_model=False,
        tags={
            "method": "Fast-JEPA",
            "task": "forklift",
            "target_shape": "16x7",
            "code_commit": os.environ.get("CODE_COMMIT", "unknown"),
        },
    )
    if int(os.environ.get("RANK", "0")) == 0:
        logger.log_hyperparams(
            {
                "steps": options.steps,
                "devices": options.devices,
                "per_device_batch_size": options.batch_size,
                "global_batch_size": options.devices * options.batch_size,
                "dataset": options.dataset.name,
                "horizon": options.horizon,
                "seed": options.seed,
                "rolling_window_size": options.rolling_window_size,
                "rolling_loaders": options.rolling_loaders,
            }
        )
    return logger
