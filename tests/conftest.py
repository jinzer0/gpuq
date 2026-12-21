"""Shared fixtures (owned by the coordinator; workers add fixtures in their own conftest
files under their test directories, never here)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # make `import fakes` work

from fakes import (
    TEST_HOSTS,
    FakeClock,  # noqa: E402
)

from gpuq.config import Config, config_from_dict  # noqa: E402


@pytest.fixture(autouse=True)
def _no_systemd_scope(monkeypatch):
    """Daemons started by tests run as plain detached processes, not in a systemd user scope
    (tests that exercise the scope set GPUQ_SYSTEMD_SCOPE themselves)."""
    monkeypatch.setenv("GPUQ_SYSTEMD_SCOPE", "0")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def gpuq_home(tmp_path: Path) -> Path:
    """Isolated data dir; never touch the real ~/.local/share/gpuq in tests."""
    home = tmp_path / "gpuq-home"
    home.mkdir()
    return home


@pytest.fixture
def config(gpuq_home: Path) -> Config:
    """Default hosts (local:1, local:2, rtx5090:0) with storage under a tmp dir.
    Project 'remote-ok' may use rtx5090; others are local-only."""
    return config_from_dict(
        {
            "storage": {
                "database": str(gpuq_home / "jobs.db"),
                "jobs_dir": str(gpuq_home / "jobs"),
                # AF_UNIX paths are limited to ~107 bytes: keep the socket short.
                "socket": f"/tmp/gpuq-test-{os.getpid()}-{abs(hash(str(gpuq_home))) % 10**8}.sock",
                "lock_file": str(gpuq_home / "daemon.lock"),
                "daemon_log": str(gpuq_home / "daemon.log"),
            },
            "hosts": TEST_HOSTS,
            "projects": {"remote-ok": {"rtx5090": {"enabled": True}}},
        }
    )
