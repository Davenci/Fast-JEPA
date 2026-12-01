"""Regression tests for PyTorch IPC when TMPDIR is on the project CPFS mount."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import suppress
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "rolling_cache"))
case_results = []


def run_worker_case(worker_count: int) -> dict:
    import multiprocessing.connection as connection

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from rolling_cache.ipc import configure_linux_abstract_sockets

    configure_linux_abstract_sockets()
    configure_linux_abstract_sockets()
    address = connection.arbitrary_address("AF_UNIX")
    if not isinstance(address, bytes) or not address.startswith(b"\0"):
        raise AssertionError("AF_UNIX IPC must use Linux abstract socket addresses")
    values = torch.arange(64)
    loader = DataLoader(
        TensorDataset(values, values * 3),
        batch_size=8,
        num_workers=worker_count,
        persistent_workers=True,
        multiprocessing_context="fork",
        prefetch_factor=2,
    )
    iterations = []
    workers = []
    try:
        for epoch in range(2):
            batches = list(loader)
            workers = list(loader._iterator._workers)
            observed = torch.cat([batch[0] for batch in batches])
            paired = torch.cat([batch[1] for batch in batches])
            torch.testing.assert_close(observed, values)
            torch.testing.assert_close(paired, values * 3)
            iterations.append({"epoch": epoch, "batches": len(batches), "samples": len(observed)})
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()
            loader._iterator = None
    alive = [worker.pid for worker in workers if worker.is_alive()]
    children = [child.pid for child in multiprocessing.active_children()]
    if alive or children:
        raise AssertionError(f"DataLoader workers remained alive: {alive}, children={children}")
    return {
        "success": True,
        "workers": worker_count,
        "iterations": iterations,
        "worker_pids": [worker.pid for worker in workers],
        "worker_exitcodes": [worker.exitcode for worker in workers],
        "active_children_after_shutdown": children,
        "temporary_directory": tempfile.gettempdir(),
        "abstract_unix_address": True,
    }


def communicate_with_deadline(process: subprocess.Popen) -> tuple[str, str, bool]:
    try:
        stdout, stderr = process.communicate(timeout=30)
        return stdout, stderr, False
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate(timeout=5)
        return stdout, stderr, True


def execute_case(worker_count: int) -> dict:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ipc-regression-", dir=root / ".tmp") as directory:
        environment = os.environ.copy()
        environment["TMPDIR"] = directory
        environment["OMP_NUM_THREADS"] = "1"
        process = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--ipc-case",
                str(worker_count),
            ],
            cwd=root,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        stdout, stderr, timed_out = communicate_with_deadline(process)
        if process.returncode == 0 and not timed_out:
            result = json.loads(stdout.strip().splitlines()[-1])
            result["temporary_directory_matches_cpfs"] = result["temporary_directory"] == directory
            result["remaining_temporary_entries"] = [
                path.name for path in Path(directory).iterdir()
            ]
        else:
            result = {"success": False, "workers": worker_count, "stdout": stdout}
        result.update(
            elapsed_seconds=time.monotonic() - started,
            timed_out=timed_out,
            exitcode=process.returncode,
            stderr=stderr,
        )
    case_results.append(result)
    report_path = root / "logs/ipc-regression.json"
    report_path.write_text(
        json.dumps({"timeout_seconds_per_case": 30, "cases": case_results}, indent=2) + "\n"
    )
    return result


class ForkliftIpcTests(unittest.TestCase):
    def check_worker_case(self, worker_count: int) -> None:
        result = execute_case(worker_count)
        self.assertFalse(result["timed_out"], result)
        self.assertTrue(result["success"], result)
        self.assertTrue(result["temporary_directory_matches_cpfs"], result)
        self.assertEqual(result["active_children_after_shutdown"], [], result)
        self.assertEqual(result["remaining_temporary_entries"], [], result)
        self.assertEqual(result["worker_exitcodes"], [0] * worker_count, result)

    def test_two_workers_complete_two_iterations_and_stop(self) -> None:
        self.check_worker_case(2)

    def test_four_workers_complete_two_iterations_and_stop(self) -> None:
        self.check_worker_case(4)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--ipc-case":
        print(json.dumps(run_worker_case(int(sys.argv[2]))))
    else:
        unittest.main()
