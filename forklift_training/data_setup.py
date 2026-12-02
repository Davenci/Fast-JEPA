from __future__ import annotations

import torch
from torch.utils.data import DataLoader, DistributedSampler

from forklift_data import (
    EpisodeSplitOptions,
    FastForkliftConfig,
    FastForkliftDataset,
    prepare_episode_split,
)
from forklift_data.source_dataset import initialize_forklift_worker
from forklift_training.configuration import RunOptions


def create_source_datasets(options: RunOptions):
    split = prepare_episode_split(
        options.dataset,
        EpisodeSplitOptions(
            output=options.output,
            episode_indices=options.episode_indices,
            resume_checkpoint=options.resume,
            seed=options.seed,
        ),
    )
    training = FastForkliftDataset(
        FastForkliftConfig(
            root=options.dataset,
            horizon=options.horizon,
            episode_indices=split.train,
        )
    )
    try:
        evaluation = FastForkliftDataset(
            FastForkliftConfig(
                root=options.dataset,
                horizon=options.horizon,
                episode_indices=split.evaluation,
                normalization_stats=training.normalization_payload(),
            )
        )
    except BaseException:
        training.close()
        raise
    if set(training.episodes) & set(evaluation.episodes):
        raise ValueError("Training and evaluation episodes must be disjoint")
    print(
        f"Episode split: train={len(training.episodes)} episodes/{len(training)} clips; "
        f"evaluation={len(evaluation.episodes)} episodes/{len(evaluation)} clips",
        flush=True,
    )
    return training, evaluation, split


def create_loaders(training, evaluation, options: RunOptions):
    shared = {
        "batch_size": options.batch_size,
        "num_workers": options.workers,
        "pin_memory": True,
        "persistent_workers": options.workers > 0,
        "worker_init_fn": initialize_forklift_worker,
    }
    if options.workers > 0:
        shared["prefetch_factor"] = 2
        shared["multiprocessing_context"] = "spawn"
    training_loader = DataLoader(
        training,
        **shared,
        shuffle=False,
        drop_last=True,
        generator=torch.Generator().manual_seed(options.seed),
    )
    evaluation_sampler = None
    if options.devices > 1:
        evaluation_sampler = DistributedSampler(evaluation, shuffle=False)
    evaluation_loader = DataLoader(
        evaluation,
        **shared,
        sampler=evaluation_sampler,
        shuffle=False,
        drop_last=False,
        generator=torch.Generator().manual_seed(options.eval_seed),
    )
    if len(training_loader) == 0:
        raise ValueError("Training split has fewer samples than one complete batch")
    return training_loader, evaluation_loader
