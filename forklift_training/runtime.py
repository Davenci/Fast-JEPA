from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


def synchronized_parameter_digest(model, world_size: int) -> str:
    digest = hashlib.sha256()
    for parameter in model.parameters():
        values = parameter.detach().contiguous().view(torch.uint8).cpu().numpy()
        digest.update(values.tobytes())
    value = digest.hexdigest()
    if world_size > 1:
        gathered = [None] * world_size
        torch.distributed.all_gather_object(gathered, value)
        if len(set(gathered)) != 1:
            raise RuntimeError("Model parameters differ between distributed ranks")
    return value


class TrainingStateCallback(Callback):
    def __init__(self, run_dir: Path, save_every: int):
        super().__init__()
        self.run_dir = run_dir
        self.save_every = save_every

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            (self.run_dir / "checkpoints").mkdir(exist_ok=True)
        trainer.strategy.barrier("forklift_checkpoint_directory")

    # Lightning fixes this hook signature; its API exceeds the local argument budget.
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if step > 0 and step % self.save_every == 0:
            trainer.save_checkpoint(
                self.run_dir / "checkpoints" / f"training_step_{step}.ckpt"
            )

    def on_fit_end(self, trainer, pl_module):
        trainer.save_checkpoint(self.run_dir / "checkpoints" / "training_state.ckpt")
        parameter_digest = synchronized_parameter_digest(
            pl_module.model, trainer.world_size
        )
        if trainer.is_global_zero:
            torch.save(pl_module.model.state_dict(), self.run_dir / "weights_final.pt")
            path = self.run_dir / "run_metadata.json"
            metadata = json.loads(path.read_text())
            metadata["parameter_sha256"] = parameter_digest
            metadata["parameter_sync_verified_world_size"] = trainer.world_size
            metadata["last_checkpoint"] = str(
                self.run_dir / "checkpoints" / "training_state.ckpt"
            )
            path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
