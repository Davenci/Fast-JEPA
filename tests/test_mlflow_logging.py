from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from forklift_training.mlflow_logging import create_mlflow_logger


def make_options():
    return SimpleNamespace(
        output=Path("/mnt/data/usr/yuanyh/runs/forklift-run"),
        steps=10,
        devices=2,
        batch_size=64,
        dataset=Path("/mnt/data/EIC01/train"),
        horizon=16,
        seed=0,
        rolling_window_size=256,
        rolling_loaders=8,
    )


def mlflow_environment() -> dict[str, str]:
    return {
        "MLFLOW_ENABLE": "1",
        "MLFLOW_TRACKING_URI": "https://mlflow.example.test",
        "MLFLOW_TRACKING_USERNAME": "synthetic-user",
        "MLFLOW_TRACKING_PASSWORD": "synthetic-password",
        "MLFLOW_EXPERIMENT_NAME": "fast-jepa/forklift",
        "CODE_COMMIT": "a" * 40,
    }


def test_disabled_mlflow_does_not_construct_a_logger(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE", "0")
    assert create_mlflow_logger(make_options()) is None


def test_enabled_mlflow_constructs_rank_zero_logger_without_remote_call():
    with patch.dict(os.environ, mlflow_environment(), clear=True):
        with patch("lightning.pytorch.loggers.MLFlowLogger") as logger_type:
            logger = create_mlflow_logger(make_options())
    arguments = logger_type.call_args.kwargs
    assert arguments["experiment_name"] == "fast-jepa/forklift"
    assert arguments["run_name"] == "forklift-run"
    assert arguments["tracking_uri"] == "https://mlflow.example.test"
    assert arguments["log_model"] is False
    assert arguments["tags"]["code_commit"] == "a" * 40
    assert "MLFLOW_TRACKING_PASSWORD" not in arguments
    logger.log_hyperparams.assert_called_once()
    parameters = logger.log_hyperparams.call_args.args[0]
    assert parameters["global_batch_size"] == 128
    assert parameters["dataset"] == "train"


def test_nonzero_rank_does_not_log_hyperparameters():
    environment = {**mlflow_environment(), "RANK": "1"}
    with patch.dict(os.environ, environment, clear=True):
        with patch("lightning.pytorch.loggers.MLFlowLogger") as logger_type:
            logger = create_mlflow_logger(make_options())
    logger_type.assert_called_once()
    logger.log_hyperparams.assert_not_called()


def test_missing_mlflow_credentials_fails_without_echoing_values(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.test")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "synthetic-user")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "fast-jepa/forklift")
    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_PASSWORD") as error:
        create_mlflow_logger(make_options())
    assert "synthetic-user" not in str(error.value)


def test_invalid_enable_value_fails_fast(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE", "yes")
    with pytest.raises(ValueError, match="exactly 0 or 1"):
        create_mlflow_logger(make_options())
