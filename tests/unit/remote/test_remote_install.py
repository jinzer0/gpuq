"""gpuq remote-install: copies the packaged agent files over ssh/scp (fake runner, no SSH)."""

from __future__ import annotations

import subprocess

import pytest

from gpuq import remote_install as ri


def _ok(stdout=""):
    return lambda argv, **kw: subprocess.CompletedProcess(argv, 0, stdout, "")


def test_agent_files_ship_in_the_package():
    assert [f.name for f in ri.agent_files()] == ["gpuq_agent.py", "jobdir.py", "shim.py"]
    assert all(f.is_file() for f in ri.agent_files())


def test_install_runs_mkdir_copy_chmod_verify():
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        out = '{"agent_version": "0.1.0"}' if "version" in argv[-1] else ""
        return subprocess.CompletedProcess(argv, 0, out, "")

    out = ri.install("rtx5090", ".local/share/gpuq/agent", run=run, log=lambda m: None)
    assert out == '{"agent_version": "0.1.0"}'
    assert [c[0] for c in calls] == ["ssh", "scp", "ssh", "ssh"]
    assert all("BatchMode=yes" in c for c in calls)
    assert calls[1][-1] == "rtx5090:.local/share/gpuq/agent/"
    assert {p.rsplit("/", 1)[-1] for p in calls[1] if p.endswith(".py")} == {
        "gpuq_agent.py",
        "jobdir.py",
        "shim.py",
    }


def test_install_reports_the_failing_step():
    def run(argv, **kw):
        rc = 1 if argv[0] == "scp" else 0
        return subprocess.CompletedProcess(argv, rc, "", "Permission denied")

    with pytest.raises(RuntimeError, match="copying agent files failed.*Permission denied"):
        ri.install("h", run=run, log=lambda m: None)


@pytest.mark.parametrize(
    ("agent_path", "expected"),
    [
        (None, ".local/share/gpuq/agent"),
        ("~/.local/share/gpuq/agent/gpuq_agent.py", ".local/share/gpuq/agent"),
        ("$HOME/opt/gpuq/gpuq_agent.py", "opt/gpuq"),
    ],
)
def test_remote_dir_from_agent_path(agent_path, expected):
    assert ri.remote_dir_from_agent_path(agent_path) == expected
