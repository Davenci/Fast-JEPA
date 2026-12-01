from __future__ import annotations

import argparse
from pathlib import Path


def parse_arguments():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Evaluate forklift plans on held-out episodes"
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--cache-root", type=Path, default=root / "cache" / "forklift")
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-build-workers", type=int, default=8)
    args = parser.parse_args()
    if (
        min(args.batches, args.batch_size, args.cache_build_workers) <= 0
        or args.workers < 0
    ):
        raise ValueError("Batch counts must be positive and workers nonnegative")
    workspace = Path("/mnt/data/usr/yuanyh").resolve()
    for path in (args.output, args.cache_root):
        if not path.resolve().is_relative_to(workspace):
            raise ValueError(
                "Evaluation output and cache must be inside /mnt/data/usr/yuanyh"
            )
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Choose a new evaluation output: {args.output}")
    return args


def main() -> None:
    # 1. Parse arguments before loading model and dataset dependencies.
    args = parse_arguments()
    # 2. Evaluate the saved holdout with the unchanged Actor.
    from forklift_training.holdout import run_evaluation

    run_evaluation(args)


if __name__ == "__main__":
    main()
