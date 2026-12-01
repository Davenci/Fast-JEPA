from __future__ import annotations

from lightning.pytorch.callbacks import Callback
from torch.utils.data import DataLoader


class RollingEpochCallback(Callback):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def on_train_epoch_start(self, trainer, pl_module):
        self.dataset.set_epoch(int(trainer.current_epoch))


def shutdown_forklift_loaders(loaders: list[DataLoader]) -> None:
    """Stop persistent DataLoader consumers before closing rolling pools."""
    for loader in loaders:
        iterator = loader._iterator
        if iterator is not None:
            iterator._shutdown_workers()
            loader._iterator = None
