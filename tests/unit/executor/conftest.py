"""Fixtures for executor tests. Real processes only (sleep / sh / python -c); no GPU."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

import pytest

from gpuq.executor.local import LocalExecutor


@pytest.fixture(autouse=True)
def _fast_shim(monkeypatch):
    monkeypatch.setenv("GPUQ_SHIM_CHECK_INTERVAL", "0.1")


@pytest.fixture
def make_executor(tmp_path: Path):
    """Factory for LocalExecutors; every job they launched is cancelled at teardown."""
    made: list[LocalExecutor] = []

    def factory(**kw) -> LocalExecutor:
        ex = LocalExecutor(tmp_path / "jobs", **kw)
        made.append(ex)
        return ex

    yield factory
    for ex in made:
        if not ex.jobs_dir.exists():
            continue
        for d in ex.jobs_dir.iterdir():
            if d.name.isdigit():
                ex.cancel(int(d.name), grace_s=0.2)


@pytest.fixture
def executor(make_executor) -> LocalExecutor:
    return make_executor()


@pytest.fixture
def sibling():
    """An unrelated process started by the test (must survive cancels)."""
    p = subprocess.Popen(["sleep", "60"], start_new_session=True)
    yield p
    try:
        os.kill(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
