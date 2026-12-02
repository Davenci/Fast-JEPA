from __future__ import annotations

import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tools.dlc.launch import run_pai_command
from tools.dlc.mlflow_credentials import (
    load_mlflow_credentials,
    pai_mlflow_environment_arguments,
    parse_mlflow_credentials,
)


class MlflowCredentialTests(unittest.TestCase):
    def test_parses_only_expected_fields_without_normalizing_values(self):
        payload = parse_mlflow_credentials(
            "IGNORED=value\n"
            "MLFLOW_TRACKING_USERNAME=service@example.test\n"
            "MLFLOW_TRACKING_PASSWORD=secret=with=equals\n"
        )
        self.assertEqual(
            payload,
            {
                "MLFLOW_TRACKING_USERNAME": "service@example.test",
                "MLFLOW_TRACKING_PASSWORD": "secret=with=equals",
            },
        )

    def test_missing_credential_error_lists_names_only(self):
        with self.assertRaisesRegex(ValueError, "MLFLOW_TRACKING_PASSWORD") as error:
            parse_mlflow_credentials("MLFLOW_TRACKING_USERNAME=user-value\n")
        self.assertNotIn("user-value", str(error.exception))

    def test_environment_argument_builder_keeps_expected_keys(self):
        credentials = {
            "MLFLOW_TRACKING_USERNAME": "synthetic-user",
            "MLFLOW_TRACKING_PASSWORD": "synthetic-password",
        }
        self.assertEqual(
            pai_mlflow_environment_arguments(credentials),
            [
                "--env",
                "MLFLOW_TRACKING_USERNAME=synthetic-user",
                "--env",
                "MLFLOW_TRACKING_PASSWORD=synthetic-password",
            ],
        )

    def test_load_reads_local_secret_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env.secret"
            path.write_text(
                "MLFLOW_TRACKING_USERNAME=user\nMLFLOW_TRACKING_PASSWORD=pass\n"
            )
            self.assertEqual(
                load_mlflow_credentials(path),
                {
                    "MLFLOW_TRACKING_USERNAME": "user",
                    "MLFLOW_TRACKING_PASSWORD": "pass",
                },
            )

    def test_pai_arguments_keep_credentials_out_of_command_plan(self):
        credentials = {
            "MLFLOW_TRACKING_USERNAME": "user",
            "MLFLOW_TRACKING_PASSWORD": "pass",
        }
        arguments = pai_mlflow_environment_arguments(credentials)
        self.assertEqual(
            arguments,
            [
                "--env",
                "MLFLOW_TRACKING_USERNAME=user",
                "--env",
                "MLFLOW_TRACKING_PASSWORD=pass",
            ],
        )
        with self.assertRaisesRegex(ValueError, "expected username and password"):
            pai_mlflow_environment_arguments({"MLFLOW_TRACKING_PASSWORD": "pass"})


class PaiPythonWrapperTests(unittest.TestCase):
    def test_unexpected_exception_reports_type_without_exception_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "src" / "aliyun_agent"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "cli.py").write_text(
                "def main(arguments):\n"
                "    if arguments != ['dlc', 'create']:\n"
                "        raise ValueError('unexpected input')\n"
                "    raise RuntimeError('SYNTHETIC_ONLY_SENTINEL')\n",
                encoding="utf-8",
            )
            pai = root / "scripts" / "pai"
            pai.parent.mkdir()
            pai.write_text("", encoding="utf-8")
            stdout = StringIO()
            stderr = StringIO()
            with (
                patch.dict(
                    os.environ,
                    {"PAI_PYTHON": sys.executable, "PYTHONPATH": ""},
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                returncode = run_pai_command(pai, ["dlc", "create"], {})
        self.assertEqual(returncode, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("RuntimeError", stderr.getvalue())
        self.assertNotIn("SYNTHETIC_ONLY_SENTINEL", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
