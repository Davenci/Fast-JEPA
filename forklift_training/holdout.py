from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sdpa_policy import sdpa_kernel_context
from torch.utils.data import DataLoader
from train import configure_deterministic_math

from forklift_data import FastForkliftConfig, FastForkliftDataset
from forklift_data.targets import target_names
from forklift_training.prediction import (
    load_forklift_model,
    predict_forklift,
    prediction_errors,
    target_arrays,
)
from rolling_cache import CacheBuildOptions, create_evaluation_dataset


def create_holdout_dataset(args):
    metadata = json.loads((args.run / "run_metadata.json").read_text())
    split = json.loads((args.run / "episode_split.json").read_text())
    normalization = json.loads((args.run / "normalization_stats.json").read_text())
    dataset = FastForkliftDataset(
        FastForkliftConfig(
            root=Path(metadata["dataset"]),
            episode_indices=tuple(split["eval_episode_indices"]),
            normalization_stats=normalization,
        )
    )
    cached = create_evaluation_dataset(
        dataset,
        CacheBuildOptions(root=args.cache_root, build_workers=args.cache_build_workers),
    )
    loader = DataLoader(
        cached,
        batch_size=args.batch_size,
        num_workers=args.workers,
        shuffle=False,
        pin_memory=True,
    )
    return dataset, loader


def evaluate_batches(model, loader, normalizer, args):
    absolute_errors = np.zeros(7, dtype=np.float64)
    squared_error, count, batches = 0.0, 0, 0
    for batch in loader:
        prediction = predict_forklift(model, batch, normalizer)
        target = target_arrays(batch, normalizer)
        errors, squared, samples = prediction_errors(prediction, target)
        absolute_errors += errors
        squared_error += squared
        count += samples
        batches += 1
        if batches == 1:
            np.savez(
                args.output / "first_batch_predictions.npz",
                **prediction,
                normalized_targets=target[0],
                raw_targets=target[1],
            )
        if batches == args.batches:
            break
    if count == 0:
        raise ValueError("Holdout has no evaluation samples")
    return {
        "samples": count,
        "batches": batches,
        "target_shape": [16, 7],
        "normalized_mse": squared_error / (count * 16 * 7),
        "raw_mae_by_component": dict(
            zip(
                target_names,
                (absolute_errors / (count * 16)).tolist(),
                strict=True,
            )
        ),
        "goal": "current_image_alias_no_future_visual_input",
        "policy": "original_direct_actor_one_high_level_plan",
        "output_clipping": False,
    }


def run_evaluation(args) -> None:
    # 1. Restore the model and load its saved normalization and holdout partition.
    configure_deterministic_math(12345)
    weights = (
        args.weights if args.weights is not None else args.run / "weights_final.pt"
    )
    model, normalizer = load_forklift_model(args.run, weights)
    dataset, loader = create_holdout_dataset(args)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        # 2. Predict a 16-point plan with the unmodified Actor and decode physical units.
        with sdpa_kernel_context("math"):
            report = evaluate_batches(model, loader, normalizer, args)
        report.update(
            {"run": str(args.run.resolve()), "weights": str(weights.resolve())}
        )
        path = args.output / "metrics.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    finally:
        # 3. Release the source video readers after the offline experiment.
        dataset.close()
