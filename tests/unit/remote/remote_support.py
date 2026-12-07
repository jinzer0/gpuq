"""Test helpers for the remote tests: local fake transport, fixture nvidia-smi, process tracking."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from gpuq.contracts import jobdir
from gpuq.executor.remote import TransportError

HERE = Path(__file__).parent
AGENT = Path(jobdir.__file__).parents[1] / "agent" / "gpuq_agent.py"
STUB_SHIM = HERE / "stub_shim.py"

GPU_CSV_NORMAL = """\
0, GPU-11111111-aaaa-bbbb-cccc-000000000001, NVIDIA GeForce RTX 5090, 32607, 1234, 30900
1, GPU-22222222-aaaa-bbbb-cccc-000000000002, NVIDIA GeForce RTX 5090, 32607, 20000, 12000
2, GPU-33333333-aaaa-bbbb-cccc-000000000003, NVIDIA GeForce RTX 5090, 32607, 0, 32500
"""


class LocalTransport:
    """Runs the agent as a local subprocess instead of over SSH."""

    def __init__(self, jobs_dir: Path, nvidia_smi: str | Path = "/nonexistent/nvidia-smi"):
        self.jobs_dir = jobs_dir
        self.nvidia_smi = str(nvidia_smi)
        self.calls: list[tuple[list[str], bytes | None]] = []

    def run(self, argv, stdin, timeout_s):
        self.calls.append((list(argv), stdin))
        assert argv[0] == "python3"
        cmd = [
            sys.executable,
            argv[1],
            "--jobs-dir",
            str(self.jobs_dir),
            "--shim",
            str(STUB_SHIM),
            "--nvidia-smi",
            self.nvidia_smi,
            *argv[2:],
        ]
        p = subprocess.run(cmd, input=stdin or b"", capture_output=True, timeout=timeout_s)
        return p.returncode, p.stdout, p.stderr


class FailingTransport:
    """Every call fails like an unreachable host."""

    def __init__(self, message: str = "Connection timed out"):
        self.message = message
        self.calls: list[tuple[list[str], bytes | None]] = []

    def run(self, argv, stdin, timeout_s):
        self.calls.append((list(argv), stdin))
        raise TransportError(self.message)


class FlakyTransport:
    """Delegates to ``inner`` but fails the first ``failures`` calls."""

    def __init__(self, inner, failures: int):
        self.inner = inner
        self.failures = failures
        self.calls: list[tuple[list[str], bytes | None]] = []

    def run(self, argv, stdin, timeout_s):
        self.calls.append((list(argv), stdin))
        if self.failures > 0:
            self.failures -= 1
            raise TransportError("Connection reset")
        return self.inner.run(argv, stdin, timeout_s)


def make_fake_smi(
    directory: Path, gpu_csv: str, apps_csv: str = "", gpu_rc: int = 0, apps_rc: int = 0
) -> Path:
    """A fixture ``nvidia-smi`` that replays the given CSV text."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gpus.csv").write_text(gpu_csv)
    (directory / "apps.csv").write_text(apps_csv)
    script = directory / "fake-nvidia-smi"
    script.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        f'  *--query-gpu*) cat "{directory}/gpus.csv"; '
        f'[ {gpu_rc} -ne 0 ] && echo "NVIDIA-SMI has failed" >&2; exit {gpu_rc};;\n'
        f'  *--query-compute-apps*) cat "{directory}/apps.csv"; exit {apps_rc};;\n'
        "esac\n"
        "exit 9\n"
    )
    script.chmod(0o755)
    return script


def is_live(pid: int) -> bool:
    return jobdir.proc_alive(pid, None)


def wait_until(predicate, timeout: float = 15.0, interval: float = 0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not met within timeout")


def kill_leftovers(jobs_dir: Path, extra_pids: list[int]) -> None:
    """Teardown: kill only what the test started (job sessions in jobs_dir + tracked pids)."""
    for pid in extra_pids:
        _kill(pid, group=False)
    if not jobs_dir.exists():
        return
    for d in jobs_dir.iterdir():
        try:
            meta = json.loads((d / jobdir.META_FILE).read_text())  # raw: tests may corrupt it
            pid, start = int(meta["pid"]), meta.get("pid_start_time")
            shim, shim_start = int(meta["shim_pid"]), meta.get("shim_start_time")
        except (OSError, ValueError, KeyError):
            continue
        if jobdir.proc_alive(pid, start):
            _kill(pid, group=True)
        if jobdir.proc_alive(shim, shim_start):
            _kill(shim, group=True)


def _kill(pid: int, group: bool) -> None:
    try:
        if group:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
