"""CLI test fixtures: isolated config/socket, a fake IPC daemon, and an in-process runner."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from cli_fake_daemon import FakeDaemon, status_data
from fakes import TEST_HOSTS

import gpuq.daemon
from gpuq.cli import run


class _NoStdin:
    """stdin stand-in: any read means the CLI tried to prompt."""

    def read(self, *a):
        raise AssertionError("CLI read from stdin")

    readline = readlines = __iter__ = read

    def isatty(self) -> bool:
        return False


@pytest.fixture(autouse=True)
def cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[SimpleNamespace]:
    sockdir = tempfile.mkdtemp(prefix="gq")  # AF_UNIX paths must be short
    sock = os.path.join(sockdir, "d.sock")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"storage:\n  socket: {sock}\n  daemon_log: {tmp_path / 'daemon.log'}\n"
        f"hosts: {json.dumps(TEST_HOSTS)}\n"  # JSON is valid YAML
    )
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("GPUQ_CONFIG", str(cfg))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("GPUQ_OUTPUT", raising=False)
    monkeypatch.delenv("GPUQ_DEBUG", raising=False)
    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, "stdin", _NoStdin())
    calls: list[str] = []

    def no_autostart(config, timeout_s=10.0):
        calls.append("ensure_running")
        raise NotImplementedError

    monkeypatch.setattr(gpuq.daemon, "ensure_running", no_autostart)
    monkeypatch.setattr(gpuq.daemon, "stop", lambda config, timeout_s=30.0: False)
    yield SimpleNamespace(sock=sock, cfg=cfg, work=work, autostart_calls=calls, tmp=tmp_path)
    shutil.rmtree(sockdir, ignore_errors=True)


@pytest.fixture
def daemon(cli_env) -> Iterator[FakeDaemon]:
    fake = FakeDaemon(cli_env.sock).start()
    fake.on("status", lambda a: status_data(a.get("project")))
    yield fake
    fake.stop()


@pytest.fixture
def cli(capsys):
    """cli("submit", "--vram", "40G", "--", "python", "x.py") -> Result(code, out, err)."""

    def _run(*argv: str):
        code = run(list(argv))
        cap = capsys.readouterr()
        return SimpleNamespace(code=code, out=cap.out, err=cap.err, text=cap.out + cap.err)

    return _run
