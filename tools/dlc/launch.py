from __future__ import annotations

import argparse
import configparser
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from tools.dlc.job_plan import (
    JobOptions,
    JobPlan,
    create_plan,
    pai_create_arguments,
    plan_from_dict,
)
from tools.dlc.mlflow_credentials import (
    load_mlflow_credentials,
    pai_mlflow_environment_arguments,
    redact_mlflow_output,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preview a Fast-JEPA DLC job; prepare and submit are explicit actions"
    )
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--pai",
        type=Path,
        default=Path("/home/yyh/project/aliyun/aliyun_agent/scripts/pai"),
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--prepare", action="store_true", help="Create a committed code snapshot"
    )
    action.add_argument(
        "--submit", action="store_true", help="Submit a previously prepared plan"
    )
    defaults = JobOptions("example", ".")
    integer_names = (
        "gpus",
        "cpu-per-gpu",
        "memory-per-gpu-gib",
        "shm-gib",
        "priority",
        "steps",
        "batch-size",
        "workers",
        "cache-build-workers",
        "rolling-loaders",
        "rolling-window-size",
        "save-every",
        "eval-every",
        "eval-batches",
    )
    for name in integer_names:
        parser.add_argument(
            f"--{name}", type=int, default=getattr(defaults, name.replace("-", "_"))
        )
    for name in (
        "dataset",
        "image",
        "runtime-root",
        "cache-root",
        "snapshot-root",
        "output-root",
    ):
        parser.add_argument(
            f"--{name}", default=getattr(defaults, name.replace("-", "_"))
        )
    parser.add_argument(
        "--memory-budget-gib",
        type=float,
        default=defaults.memory_budget_gib,
    )
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--mlflow-uri", default=defaults.mlflow_uri)
    parser.add_argument(
        "--mlflow-experiment-name", default=defaults.mlflow_experiment_name
    )
    parser.add_argument("--episode-indices")
    return parser.parse_args()


def read_git(repo: Path, arguments: list[str]) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def make_options(args: argparse.Namespace) -> JobOptions:
    values = vars(args).copy()
    for name in ("pai", "prepare", "submit", "no_mlflow"):
        values.pop(name)
    values["repo"] = str(args.repo.resolve())
    values["mlflow_enabled"] = not args.no_mlflow
    return JobOptions(**values)


def validate_registration(plan: JobPlan, pai: Path) -> None:
    if not pai.is_file() or not os.access(pai, os.X_OK):
        raise FileNotFoundError(f"Executable pai CLI not found: {pai}")
    path = pai.resolve().parents[1] / "projects" / "fast-jepa.ini"
    if not path.is_file():
        raise FileNotFoundError(
            f"Register tools/dlc/fast-jepa.ini at {path} before preparing"
        )
    config = configparser.ConfigParser(interpolation=None)
    config.read(path)
    expected = {
        "local": plan.options.repo,
        "remote": plan.options.runtime_root,
        "snapshot_root": plan.options.snapshot_root,
        "output_root": plan.options.output_root,
        "image": plan.options.image,
    }
    if config["project"]["name"] != "fast-jepa":
        raise ValueError("Registered project must be named fast-jepa")
    if config["project"]["account"] != "seer-group":
        raise ValueError(
            "Registered project must use the configured seer-group account"
        )
    for name, value in expected.items():
        if config["repo"][name] != value:
            raise ValueError(f"Registered [repo] {name} does not match this plan")


def cloud_preflight(plan: JobPlan, prepared: bool) -> None:
    options = plan.options
    q = shlex.quote
    paths = (
        options.runtime_root,
        options.cache_root,
        options.snapshot_root,
        options.output_root,
        plan.snapshot,
        plan.output,
    )
    lines = ["set -euo pipefail"]
    for value in paths:
        lines.append(
            f'case "$(realpath -m {q(value)})" in '
            "/mnt/data/usr/yuanyh/*) ;; *) exit 21 ;; esac"
        )
    lines += [
        f'test "$(git -C {q(options.runtime_root)} rev-parse HEAD)" = {q(plan.commit)}',
        f"test -x {q(options.runtime_root + '/.venv/bin/python')}",
        f"test -d {q(options.runtime_root + '/.libs/usr/lib/x86_64-linux-gnu')}",
        f"test -f {q(options.dataset + '/meta/info.json')}",
        f"test ! -e {q(plan.output)}",
    ]
    geometry_check = (
        "from rolling_cache import validate_rolling_geometry; "
        f"validate_rolling_geometry(512, {options.batch_size}, {options.gpus}, "
        f"window_size={options.rolling_window_size}, num_loaders={options.rolling_loaders})"
    )
    lines.append(
        "env PYTHONDONTWRITEBYTECODE=1 "
        f"PYTHONPATH={q(options.runtime_root + ':' + options.runtime_root + '/rolling_cache')} "
        f"{q(options.runtime_root + '/.venv/bin/python')} -c {q(geometry_check)}"
    )
    if options.episode_indices is not None:
        lines.append(f"test -f {q(options.episode_indices)}")
    if prepared:
        lines += [
            f'test "$(git -C {q(plan.snapshot)} rev-parse HEAD)" = {q(plan.commit)}',
            f"test -f {q(plan.snapshot + '/scripts/train_forklift_distributed.sh')}",
            f'test -z "$(git --no-optional-locks -C {q(plan.snapshot)} status --porcelain)"',
        ]
    else:
        lines.append(f"test ! -e {q(plan.snapshot)}")
    subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-p",
            "1012",
            "root@139.224.9.204",
            "\n".join(lines),
        ],
        check=True,
    )


def secret_file_path(pai: Path) -> Path:
    return pai.resolve().parents[1] / ".env.secret"


pai_python_bootstrap = """import json
import sys

try:
    from aliyun_agent.cli import main
    arguments = json.load(sys.stdin)
    if (
        not isinstance(arguments, list)
        or any(not isinstance(value, str) for value in arguments)
    ):
        raise TypeError("PAI arguments must be a list of strings")
    return_code = main(arguments)
except SystemExit as error:
    if error.code is None or isinstance(error.code, int):
        raise
    print(f"PAI wrapper error type: {type(error).__name__}", file=sys.stderr)
    raise SystemExit(1)
except BaseException as error:
    print(f"PAI wrapper error type: {type(error).__name__}", file=sys.stderr)
    raise SystemExit(1)
raise SystemExit(return_code if isinstance(return_code, int) else 0)
"""


def run_pai_command(
    pai: Path, arguments: list[str], credentials: dict[str, str]
) -> int:
    root = pai.resolve().parents[1]
    interpreter = os.environ.get("PAI_PYTHON") or str(root / ".venv" / "bin" / "python")
    environment = os.environ.copy()
    environment.pop("MLFLOW_TRACKING_USERNAME", None)
    environment.pop("MLFLOW_TRACKING_PASSWORD", None)
    python_path = [str(root / "src")]
    if environment.get("PYTHONPATH"):
        python_path.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_path)
    try:
        result = subprocess.run(
            [interpreter, "-c", pai_python_bootstrap],
            input=json.dumps(arguments),
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
        )
    except OSError as error:
        raise RuntimeError(
            f"Could not start PAI Python ({type(error).__name__})"
        ) from None
    stdout = redact_mlflow_output(result.stdout or "", credentials)
    stderr = redact_mlflow_output(result.stderr or "", credentials)
    if stdout:
        end = "" if stdout.endswith("\n") else "\n"
        print(stdout, end=end)
    if stderr:
        end = "" if stderr.endswith("\n") else "\n"
        print(stderr, end=end, file=sys.stderr)
    return result.returncode


def show_plan(plan: JobPlan, state_root: Path, pai: Path) -> None:
    options = plan.options
    print("Preview only: no snapshot is created and no DLC job is submitted.")
    print(f"commit: {plan.commit}")
    print(f"snapshot: {plan.snapshot}")
    print(f"output: {plan.output}")
    print(
        f"resources: 1 Worker Pod, {options.gpus} GPUs, "
        f"{options.cpu_per_gpu * options.gpus} CPUs, "
        f"{options.memory_per_gpu_gib * options.gpus} GiB memory, "
        f"{options.shm_gib} GiB shared memory"
    )
    print(f"image: {options.image}")
    print(f"dataset: {options.dataset}")
    print(
        f"per-GPU batch: {options.batch_size}; global batch: {options.batch_size * options.gpus}"
    )
    if options.mlflow_enabled:
        print(
            f"MLflow: enabled ({options.mlflow_uri}, {options.mlflow_experiment_name})"
        )
        print(
            "Credentials: MLFLOW_TRACKING_USERNAME/PASSWORD from .env.secret at submit; values omitted"
        )
    else:
        print("MLflow: disabled")
    print("\nUserCommand:\n" + plan.command)
    print("Prepared command file: " + str(state_root / "command.sh"))
    print(
        shlex.join([str(pai), *pai_create_arguments(plan, state_root / "command.sh")])
    )


def prepare_plan(plan: JobPlan, state_root: Path, pai: Path) -> None:
    if state_root.exists():
        raise FileExistsError(
            f"Prepared plan path already exists; choose a new label: {state_root}"
        )
    validate_registration(plan, pai)
    if plan.options.mlflow_enabled:
        load_mlflow_credentials(secret_file_path(pai))
    cloud_preflight(plan, prepared=False)
    options = plan.options
    command = [
        str(pai),
        "sync",
        "code",
        "--lock",
        "--project",
        "fast-jepa",
        "--repo",
        options.repo,
        "--remote",
        options.runtime_root,
        "--host",
        "139.224.9.204",
        "--port",
        "1012",
        "--label",
        options.label,
        "--snapshot-root",
        options.snapshot_root,
        "--output-root",
        options.output_root,
        "--output-name",
        Path(plan.output).name,
        "--no-link",
    ]
    subprocess.run(command, check=True, env={**os.environ, "TZ": "Asia/Shanghai"})
    cloud_preflight(plan, prepared=True)
    state_root.mkdir(parents=True, exist_ok=False)
    (state_root / "command.sh").write_text(plan.command, encoding="utf-8")
    (state_root / "plan.json").write_text(
        json.dumps(plan.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared snapshot and plan: {state_root}")
    print(
        "No DLC job has been submitted. Repeat the same options with --submit to submit."
    )


def load_prepared_plan(options: JobOptions, state_root: Path) -> JobPlan:
    plan = plan_from_dict(json.loads((state_root / "plan.json").read_text()))
    if plan.options != options:
        raise ValueError(
            "Submission options differ from the prepared plan; repeat its exact options"
        )
    command = (state_root / "command.sh").read_text()
    if command != plan.command:
        raise ValueError("Prepared UserCommand has changed")
    return plan


def submit_plan(plan: JobPlan, state_root: Path, pai: Path) -> None:
    marker = state_root / "submission-attempt.json"
    if marker.exists():
        raise FileExistsError(
            "A submission was already attempted; check DLC before starting another job"
        )
    validate_registration(plan, pai)
    cloud_preflight(plan, prepared=True)
    credentials = (
        load_mlflow_credentials(secret_file_path(pai))
        if plan.options.mlflow_enabled
        else {}
    )
    arguments = [*pai_create_arguments(plan, state_root / "command.sh"), "--yes"]
    arguments.extend(
        pai_mlflow_environment_arguments(credentials) if credentials else []
    )
    with marker.open("x", encoding="utf-8") as stream:
        json.dump({"status": "started", "commit": plan.commit}, stream)
    returncode = run_pai_command(pai, arguments, credentials)
    marker.write_text(
        json.dumps(
            {
                "status": "finished",
                "returncode": returncode,
                "commit": plan.commit,
            }
        )
        + "\n"
    )
    if returncode != 0:
        raise RuntimeError(
            f"PAI DLC submission failed with exit code {returncode}; "
            "inspect the masked CLI output and check whether a task was created"
        )


def main() -> None:
    # 1. Resolve the exact local source commit and validate the requested job.
    args = parse_arguments()
    options = make_options(args)
    repo = Path(options.repo)
    commit = read_git(repo, ["rev-parse", "HEAD"])
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    plan = create_plan(options, commit, timestamp)
    state_root = repo / ".cache" / "dlc" / options.label
    # 2. Preview without creating files, snapshots, or cloud jobs.
    if not args.prepare and not args.submit:
        if read_git(repo, ["status", "--porcelain"]):
            print(
                "Uncommitted changes: preview describes HEAD; preparation requires a clean reviewed commit."
            )
        show_plan(plan, state_root, args.pai)
        return
    if read_git(repo, ["status", "--porcelain"]):
        raise ValueError(
            "Commit and review local changes before preparing or submitting"
        )
    # 3. Prepare a code snapshot or submit the already prepared exact plan.
    if args.prepare:
        prepare_plan(plan, state_root, args.pai)
    else:
        plan = load_prepared_plan(options, state_root)
        if plan.commit != commit:
            raise ValueError("Local HEAD differs from the prepared snapshot")
        submit_plan(plan, state_root, args.pai)


if __name__ == "__main__":
    main()
