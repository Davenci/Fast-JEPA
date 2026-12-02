from __future__ import annotations

import re
import shlex
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

workspace_root = Path("/mnt/data/usr/yuanyh")
default_image = (
    "dsw-registry-vpc.cn-shanghai.cr.aliyuncs.com/pai/pytorch:"
    "2.7.1-gpu-py310-cu128-ubuntu24.04-accl-b244fc94-1764401921"
)


@dataclass(frozen=True)
class JobOptions:
    label: str
    repo: str
    dataset: str = "/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/train"
    image: str = default_image
    gpus: int = 2
    cpu_per_gpu: int = 8
    memory_per_gpu_gib: int = 48
    shm_gib: int = 96
    priority: int = 9
    steps: int = 10
    batch_size: int = 64
    workers: int = 4
    cache_build_workers: int = 8
    rolling_loaders: int = 8
    rolling_window_size: int = 256
    memory_budget_gib: float = 8.0
    save_every: int = 5
    eval_every: int = 5
    eval_batches: int = 1
    runtime_root: str = "/mnt/data/usr/yuanyh/Fast-JEPA"
    cache_root: str = "/mnt/data/usr/yuanyh/cache/fast-jepa"
    snapshot_root: str = "/mnt/data/usr/yuanyh/codes/runs"
    output_root: str = "/mnt/data/usr/yuanyh/runs"
    episode_indices: str | None = None
    mlflow_enabled: bool = True
    mlflow_uri: str = "https://mlflow.seer-robotics.cn"
    mlflow_experiment_name: str = "fast-jepa/forklift"


@dataclass(frozen=True)
class JobPlan:
    options: JobOptions
    commit: str
    timestamp: str
    snapshot: str
    output: str
    command: str

    def as_dict(self) -> dict:
        return asdict(self)


def validate_options(options: JobOptions) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", options.label):
        raise ValueError(
            "label must contain 1-64 letters, digits, dots, underscores or hyphens"
        )
    numeric = (
        options.gpus,
        options.cpu_per_gpu,
        options.memory_per_gpu_gib,
        options.shm_gib,
        options.steps,
        options.batch_size,
        options.cache_build_workers,
        options.rolling_loaders,
        options.rolling_window_size,
        options.memory_budget_gib,
        options.save_every,
        options.eval_every,
        options.eval_batches,
    )
    if min(numeric) <= 0 or options.batch_size < 2 or options.workers < 0:
        raise ValueError("Sizes must be positive; batch must be >=2 and workers >=0")
    if not 1 <= options.priority <= 9:
        raise ValueError("priority must be between 1 and 9")
    for value in (
        options.runtime_root,
        options.cache_root,
        options.snapshot_root,
        options.output_root,
        options.episode_indices,
    ):
        if value is not None:
            validate_workspace_path(value)
    if options.mlflow_enabled:
        tracking_uri = urlsplit(options.mlflow_uri)
        if (
            tracking_uri.scheme != "https"
            or not tracking_uri.netloc
            or tracking_uri.username
            or tracking_uri.password
            or tracking_uri.query
            or tracking_uri.fragment
        ):
            raise ValueError(
                "MLflow URI must be HTTPS and must not contain credentials or query data"
            )
    if options.mlflow_enabled and not options.mlflow_experiment_name.strip():
        raise ValueError("MLflow experiment name must not be empty")
    if not Path(options.dataset).is_absolute():
        raise ValueError("dataset must be an absolute path")
    if ":" not in options.image.rsplit("/", 1)[-1]:
        raise ValueError("image must contain an explicit tag")


def validate_workspace_path(value: str) -> None:
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected an absolute workspace path without '..': {value}")
    if not path.is_relative_to(workspace_root):
        raise ValueError(f"Path must be inside {workspace_root}: {value}")
    if path == workspace_root:
        raise ValueError("Choose a subdirectory of the workspace")


def create_plan(options: JobOptions, commit: str, timestamp: str) -> JobPlan:
    validate_options(options)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be a complete Git SHA")
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}", timestamp):
        raise ValueError("timestamp must have format YYYYMMDD-HHMMSS")
    snapshot = f"{options.snapshot_root}/{timestamp[:8]}-{commit[:7]}-{options.label}"
    output = f"{options.output_root}/{timestamp}-{options.label}"
    command = render_command(options, snapshot, output, commit)
    return JobPlan(options, commit, timestamp, snapshot, output, command)


def render_command(options: JobOptions, snapshot: str, output: str, commit: str) -> str:
    values = {
        "CODE_COMMIT": commit,
        "FAST_JEPA_RUNTIME_ROOT": options.runtime_root,
        "FAST_JEPA_PYTHON": f"{options.runtime_root}/.venv/bin/python",
        "NPROC_PER_NODE": str(options.gpus),
        "NCCL_IB_DISABLE": "1",
        "OUTPUT_DIR": output,
        "MLFLOW_ENABLE": "1" if options.mlflow_enabled else "0",
    }
    if options.mlflow_enabled:
        values["MLFLOW_TRACKING_URI"] = options.mlflow_uri
        values["MLFLOW_EXPERIMENT_NAME"] = options.mlflow_experiment_name
    args = training_arguments(options, output)
    lines = [f"cd {shlex.quote(snapshot)} || exit 1", "set -eu"]
    lines.extend(f"export {key}={shlex.quote(value)}" for key, value in values.items())
    lines.append("exec bash scripts/train_forklift_distributed.sh " + shlex.join(args))
    return "\n".join(lines) + "\n"


def training_arguments(options: JobOptions, output: str) -> list[str]:
    values = {
        "dataset": options.dataset,
        "output": output,
        "cache-root": options.cache_root,
        "steps": options.steps,
        "batch-size": options.batch_size,
        "workers": options.workers,
        "cache-build-workers": options.cache_build_workers,
        "rolling-loaders": options.rolling_loaders,
        "rolling-window-size": options.rolling_window_size,
        "memory-budget-gib": options.memory_budget_gib,
        "save-every": options.save_every,
        "eval-every": options.eval_every,
        "eval-batches": options.eval_batches,
    }
    if options.episode_indices is not None:
        values["episode-indices"] = options.episode_indices
    return [part for key, value in values.items() for part in (f"--{key}", str(value))]


def pai_create_arguments(plan: JobPlan, command_path: Path) -> list[str]:
    options = plan.options
    return [
        "dlc",
        "create",
        "--project",
        "fast-jepa",
        "--name",
        f"fast-jepa-{options.label}",
        "--description",
        (
            f"CODE_COMMIT={plan.commit} / single-image / 16x7 / "
            f"{options.gpus}gpu / steps={options.steps} / DATA_ROOT={options.dataset}"
        ),
        "--cmd-file",
        str(command_path),
        "--image",
        options.image,
        "--gpus",
        str(options.gpus),
        "--per-gpu-cpu",
        str(options.cpu_per_gpu),
        "--per-gpu-mem",
        str(options.memory_per_gpu_gib),
        "--shm",
        f"{options.shm_gib}Gi",
        "--priority",
        str(options.priority),
    ]


def plan_from_dict(payload: dict) -> JobPlan:
    expected = {"options", "commit", "timestamp", "snapshot", "output", "command"}
    if set(payload) != expected:
        raise ValueError("Prepared plan has unexpected or missing fields")
    options = JobOptions(**payload["options"])
    plan = create_plan(options, payload["commit"], payload["timestamp"])
    if plan.as_dict() != payload:
        raise ValueError("Prepared plan does not match its options and commit")
    return plan
