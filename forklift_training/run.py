from forklift_training.configuration import parse_arguments


def main() -> None:
    # 1. Parse arguments before importing the GPU training stack.
    options = parse_arguments()
    # 2. Execute the validated experiment through the unchanged Fast-JEPA model.
    from forklift_training.experiment import run_experiment

    run_experiment(options)


if __name__ == "__main__":
    main()
