from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from forklift_training.runtime import (
    TrainingStateCallback,
    synchronized_parameter_digest,
)


def test_checkpoint_hook_participates_on_nonzero_rank(tmp_path: Path):
    trainer = SimpleNamespace(
        global_step=2, is_global_zero=False, save_checkpoint=Mock()
    )
    callback = TrainingStateCallback(tmp_path, save_every=2)
    callback.on_train_batch_end(trainer, None, None, None, 1)
    trainer.save_checkpoint.assert_called_once_with(
        tmp_path / "checkpoints" / "training_step_2.ckpt"
    )


def test_parameter_digest_rejects_unsynchronized_ranks(monkeypatch):
    model = torch.nn.Linear(2, 2)

    def gather(values, local):
        values[:] = [local, "different"]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="differ between"):
        synchronized_parameter_digest(model, world_size=2)


def test_parameter_digest_verifies_synchronized_ranks(monkeypatch):
    model = torch.nn.Linear(2, 2)

    def gather(values, local):
        values[:] = [local, local]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    value = synchronized_parameter_digest(model, world_size=2)
    assert value == synchronized_parameter_digest(model, world_size=1)
    assert len(value) == 64
