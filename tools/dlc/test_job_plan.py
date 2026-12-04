from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tools.dlc.job_plan import (
    JobOptions,
    create_plan,
    pai_create_arguments,
    plan_from_dict,
    render_command,
)
from tools.dlc.launch import (
    cloud_preflight,
    load_prepared_plan,
    main,
    parse_arguments,
    prepare_plan,
    submit_plan,
)


class DlcPlanTests(unittest.TestCase):
    def setUp(self):
        self.options = JobOptions("forklift-smoke", "/home/yyh/project/Fast-JEPA")
        self.plan = create_plan(self.options, "a" * 40, "20261201-120000")

    def test_default_resources_and_commands_use_two_gpus(self):
        command = self.plan.command
        self.assertIn("NPROC_PER_NODE=2", command)
        self.assertIn("FAST_JEPA_RUNTIME_ROOT=/mnt/data/usr/yuanyh/Fast-JEPA", command)
        self.assertIn("scripts/train_forklift_distributed.sh", command)
        self.assertIn("--batch-size 256", command)
        self.assertIn("--workers 4", command)
        self.assertIn("--rolling-window-size 512", command)
        self.assertIn("MLFLOW_ENABLE=1", command)
        self.assertIn("MLFLOW_TRACKING_URI=https://mlflow.seer-robotics.cn", command)
        self.assertIn("MLFLOW_EXPERIMENT_NAME=pretrain-fm", command)
        self.assertNotIn("MLFLOW_TRACKING_PASSWORD", command)
        self.assertNotIn("--devices", command)
        arguments = pai_create_arguments(self.plan, Path("/project/.cache/command.sh"))
        self.assertEqual(arguments[arguments.index("--project") + 1], "fast-jepa")
        self.assertEqual(arguments[arguments.index("--shm") + 1], "96Gi")
        self.assertNotIn("--yes", arguments)

    def test_memory_budget_cli_default_matches_job_plan(self):
        with patch("sys.argv", ["launch", "--label", "smoke"]):
            options = parse_arguments()
        self.assertEqual(options.memory_budget_gib, self.options.memory_budget_gib)

    def test_cloud_preflight_uses_current_dev_ssh_port(self):
        with patch("tools.dlc.launch.subprocess.run") as run:
            cloud_preflight(self.plan, prepared=False)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("-p") + 1], "1012")

    def test_prepare_sync_uses_current_dev_ssh_port(self):
        options = replace(self.options, mlflow_enabled=False)
        plan = create_plan(options, "a" * 40, "20261201-120000")
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("tools.dlc.launch.validate_registration"),
                patch("tools.dlc.launch.cloud_preflight"),
                patch("tools.dlc.launch.subprocess.run") as run,
            ):
                prepare_plan(plan, Path(directory) / "prepared", Path("/tools/pai"))
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--port") + 1], "1012")

    def test_mlflow_can_be_disabled_without_secret_credentials(self):
        options = replace(self.options, mlflow_enabled=False)
        plan = create_plan(options, "a" * 40, "20261201-120000")
        self.assertIn("MLFLOW_ENABLE=0", plan.command)
        self.assertNotIn("MLFLOW_TRACKING_URI=", plan.command)
        self.assertNotIn("MLFLOW_EXPERIMENT_NAME=", plan.command)

    def test_mlflow_uri_rejects_embedded_credentials_and_query(self):
        invalid_uris = (
            "https://user:secret@example.test",
            "https://example.test/?token=secret",
            "http://example.test",
        )
        for uri in invalid_uris:
            with self.subTest(uri=uri):
                with self.assertRaisesRegex(ValueError, "must not contain credentials"):
                    create_plan(
                        replace(self.options, mlflow_uri=uri),
                        "a" * 40,
                        "20261201-120000",
                    )

    def test_output_and_snapshot_have_separate_workspace_paths(self):
        self.assertEqual(
            self.plan.output, "/mnt/data/usr/yuanyh/runs/20261201-120000-forklift-smoke"
        )
        self.assertNotIn(self.plan.snapshot + "/", self.plan.output)
        self.assertEqual(plan_from_dict(self.plan.as_dict()), self.plan)
        with tempfile.TemporaryDirectory() as directory:
            missing_snapshot = str(Path(directory) / "missing-snapshot")
            command = render_command(
                self.options, missing_snapshot, self.plan.output, self.plan.commit
            )
            first_line = command.splitlines()[0]
            result = subprocess.run(
                ["bash", "-c", first_line + "\nprintf reached"],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")

    def test_user_command_preamble_runs_in_posix_shell(self):
        with tempfile.TemporaryDirectory() as directory:
            command = render_command(
                self.options, directory, self.plan.output, self.plan.commit
            )
            preamble = "\n".join(command.splitlines()[1:-1])
            result = subprocess.run(
                ["sh", "-c", preamble + "\nprintf reached"],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "reached")
        self.assertNotIn("pipefail", command)

    def test_workspace_escape_and_invalid_sizes_are_rejected(self):
        bad_options = (
            replace(self.options, output_root="/tmp/runs"),
            replace(self.options, output_root="/mnt/data/usr/yuanyh/../other"),
            replace(self.options, rolling_window_size=0),
            replace(self.options, batch_size=1),
            replace(self.options, label="bad;label"),
        )
        for options in bad_options:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    create_plan(options, "a" * 40, "20261201-120000")

    def test_prepared_command_cannot_be_tampered_with(self):
        payload = self.plan.as_dict()
        payload["command"] += "unexpected command\n"
        with self.assertRaisesRegex(ValueError, "does not match"):
            plan_from_dict(payload)

    def test_missing_prepared_plan_never_submits(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_prepared_plan(self.options, Path(directory))

    def test_different_options_cannot_use_existing_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "plan.json").write_text(json.dumps(self.plan.as_dict()))
            (root / "command.sh").write_text(self.plan.command)
            with self.assertRaisesRegex(ValueError, "options differ"):
                load_prepared_plan(replace(self.options, steps=100), root)

    def test_duplicate_submission_is_blocked_before_cloud_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "submission-attempt.json").write_text("{}")
            with patch("tools.dlc.launch.subprocess.run") as run:
                with self.assertRaises(FileExistsError):
                    submit_plan(self.plan, root, Path("/tools/pai"))
                run.assert_not_called()

    def test_submit_sends_credentials_via_stdin_and_redacts_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            credentials = {
                "MLFLOW_TRACKING_USERNAME": "synthetic-user",
                "MLFLOW_TRACKING_PASSWORD": "synthetic-password",
            }
            result = subprocess.CompletedProcess(
                ["python"],
                returncode=0,
                stdout="submitted synthetic-user with synthetic-password\n",
                stderr="diagnostic synthetic-user synthetic-password\n",
            )
            stdout = StringIO()
            stderr = StringIO()
            with (
                patch("tools.dlc.launch.validate_registration"),
                patch("tools.dlc.launch.cloud_preflight"),
                patch(
                    "tools.dlc.launch.load_mlflow_credentials", return_value=credentials
                ),
                patch("tools.dlc.launch.subprocess.run", return_value=result) as run,
                patch.dict(
                    "os.environ",
                    {
                        "PAI_PYTHON": "/usr/bin/python-test",
                        "MLFLOW_TRACKING_USERNAME": "inherited-user",
                        "MLFLOW_TRACKING_PASSWORD": "inherited-password",
                    },
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                submit_plan(self.plan, root, Path("/tools/aliyun_agent/scripts/pai"))
            process_arguments = run.call_args.args[0]
            input_arguments = json.loads(run.call_args.kwargs["input"])
            self.assertEqual(process_arguments[:2], ["/usr/bin/python-test", "-c"])
            self.assertNotIn("synthetic-user", process_arguments)
            self.assertNotIn("synthetic-password", process_arguments)
            self.assertIn("MLFLOW_TRACKING_USERNAME=synthetic-user", input_arguments)
            self.assertIn(
                "MLFLOW_TRACKING_PASSWORD=synthetic-password", input_arguments
            )
            self.assertNotIn("MLFLOW_TRACKING_USERNAME", run.call_args.kwargs["env"])
            self.assertNotIn("MLFLOW_TRACKING_PASSWORD", run.call_args.kwargs["env"])
            self.assertNotIn("synthetic-user", stdout.getvalue())
            self.assertNotIn("synthetic-password", stdout.getvalue())
            self.assertNotIn("synthetic-user", stderr.getvalue())
            self.assertNotIn("synthetic-password", stderr.getvalue())
            self.assertIn("[REDACTED]", stdout.getvalue())
            self.assertIn("[REDACTED]", stderr.getvalue())
            marker = (root / "submission-attempt.json").read_text()
            self.assertNotIn("synthetic-user", marker)
            self.assertNotIn("synthetic-password", marker)

    def test_failed_submission_keeps_attempt_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local_plan = create_plan(
                replace(self.options, mlflow_enabled=False),
                "a" * 40,
                "20261201-120000",
            )
            with (
                patch("tools.dlc.launch.validate_registration"),
                patch("tools.dlc.launch.cloud_preflight"),
                patch(
                    "tools.dlc.launch.subprocess.run",
                    return_value=subprocess.CompletedProcess(["pai"], returncode=2),
                ),
            ):
                with self.assertRaises(RuntimeError):
                    submit_plan(local_plan, root, Path("/tools/pai"))
            marker = json.loads((root / "submission-attempt.json").read_text())
            self.assertEqual(marker["returncode"], 2)

    def test_default_preview_does_not_prepare_submit_or_write_state(self):
        with (
            patch("sys.argv", ["launch", "--label", "smoke"]),
            patch("tools.dlc.launch.read_git", return_value="a" * 40),
            patch("tools.dlc.launch.show_plan") as show,
            patch("tools.dlc.launch.prepare_plan") as prepare,
            patch("tools.dlc.launch.submit_plan") as submit,
            patch("pathlib.Path.mkdir") as mkdir,
            patch("pathlib.Path.write_text") as write,
        ):
            main()
        show.assert_called_once()
        prepare.assert_not_called()
        submit.assert_not_called()
        mkdir.assert_not_called()
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
