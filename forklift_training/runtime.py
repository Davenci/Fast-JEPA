from __future__ import annotations

import json
from pathlib import Path

import lightning as pl
import torch
from lightning.pytorch.callbacks import Callback


class ForkliftDataModule(pl.LightningDataModule):
    def __init__(self, training_loader, evaluation_loader):
        super().__init__()
        self.training_loader = training_loader
        self.evaluation_loader = evaluation_loader

    def train_dataloader(self):
        return self.training_loader

    def val_dataloader(self):
        return self.evaluation_loader

    def on_after_batch_transfer(self, batch, dataloader_idx):
        pixels = batch["pixels"]
        if pixels.dtype != torch.uint8:
            raise TypeError("Forklift caches must provide uint8 pixels")
        batch["pixels"] = pixels.float().div_(255).mul_(2).sub_(1)
        return batch


class TrainingStateCallback(Callback):
    def __init__(self, run_dir: Path, save_every: int):
        super().__init__()
        self.run_dir = run_dir
        self.save_every = save_every
        (self.run_dir / "checkpoints").mkdir(exist_ok=True)

    # Lightning fixes this hook signature; its callback API exceeds the local argument budget.
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if trainer.is_global_zero and step > 0 and step % self.save_every == 0:
            trainer.save_checkpoint(
                self.run_dir / "checkpoints" / f"training_step_{step}.ckpt"
            )

    def on_fit_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            trainer.save_checkpoint(
                self.run_dir / "checkpoints" / "training_state.ckpt"
            )
            torch.save(pl_module.model.state_dict(), self.run_dir / "weights_final.pt")
            path = self.run_dir / "run_metadata.json"
            metadata = json.loads(path.read_text())
            metadata["last_checkpoint"] = str(
                self.run_dir / "checkpoints" / "training_state.ckpt"
            )
            path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
