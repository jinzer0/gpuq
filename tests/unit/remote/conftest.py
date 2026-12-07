from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from remote_support import AGENT, STUB_SHIM, LocalTransport, kill_leftovers

from gpuq.executor.remote import RemoteExecutor


@pytest.fixture
def tracked_pids() -> list[int]:
    return []


@pytest.fixture
def jobs_dir(tmp_path: Path, tracked_pids: list[int]):
    d = tmp_path / "jobs"
    yield d
    kill_leftovers(d, tracked_pids)


@pytest.fixture
def spawn(tracked_pids: list[int]):
    """Start a process owned by the test; killed at teardown."""

    def _spawn(argv, **kw):
        p = subprocess.Popen(argv, **kw)
        tracked_pids.append(p.pid)
        return p

    return _spawn


@pytest.fixture
def transport(jobs_dir: Path):
    return LocalTransport(jobs_dir)


@pytest.fixture
def executor(transport, jobs_dir: Path):
    return RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=transport)


@pytest.fixture
def agent_cli(jobs_dir: Path):
    """Call the agent directly: ``agent_cli("status", "--job-id", "1")`` -> (rc, json)."""

    def run(*args, stdin: bytes | None = None, smi: str | None = None, env=None):
        cmd = [sys.executable, str(AGENT), "--jobs-dir", str(jobs_dir), "--shim", str(STUB_SHIM)]
        if smi:
            cmd += ["--nvidia-smi", smi]
        p = subprocess.run(cmd + list(args), input=stdin or b"", capture_output=True, env=env)
        lines = p.stdout.decode().strip().splitlines()
        assert len(lines) == 1, f"expected exactly one JSON line, got {p.stdout!r} / {p.stderr!r}"
        data = json.loads(lines[0])
        assert data["format_version"] == 1
        return p.returncode, data

    return run
