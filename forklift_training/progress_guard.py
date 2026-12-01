"""Reject empty epochs instead of silently repeating an exhausted data loader."""

from __future__ import annotations

from lightning.pytorch.callbacks import Callback


class RequireTrainingProgress(Callback):
    def __init__(self):
        super().__init__()
        self.epoch_start_step = 0

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start_step = int(trainer.global_step)

    def on_train_epoch_end(self, trainer, pl_module):
        if int(trainer.global_step) <= self.epoch_start_step:
            raise RuntimeError(
                f"Training epoch {int(trainer.current_epoch)} completed without an optimizer "
                "step; inspect DataLoader workers, tensor IPC and rolling-cache errors"
            )

    def on_fit_end(self, trainer, pl_module):
        if int(trainer.global_step) == 0:
            raise RuntimeError("Training ended without any optimizer step")
