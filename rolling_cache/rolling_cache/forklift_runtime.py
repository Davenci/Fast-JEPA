from __future__ import annotations

from lightning.pytorch.callbacks import Callback

from rolling_cache.distributed_forklift_cache import (
    close_forklift_datasets,
    shutdown_forklift_loaders,
)

__all__ = ["RollingEpochCallback", "close_forklift_datasets", "shutdown_forklift_loaders"]


class RollingEpochCallback(Callback):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
        self.first_epoch = None

    def on_train_epoch_start(self, trainer, pl_module):
        current_epoch = int(trainer.current_epoch)
        if self.first_epoch is None:
            self.first_epoch = current_epoch
        self.dataset.set_epoch(current_epoch - self.first_epoch)
