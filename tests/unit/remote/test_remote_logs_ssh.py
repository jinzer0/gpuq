"""Log reading (tail/grep/collapse/truncation) and SshTransport command construction."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest
from remote_support import AGENT, FailingTransport

from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import LogChunk
from gpuq.executor.remote import (
    SSH_OPTIONS,
    RemoteExecutor,
    SshTransport,
    TransportError,
)


@pytest.fixture
def job_dir(jobs_dir: Path) -> Path:
    d = jobs_dir / "1"
    d.mkdir(parents=True)
    return d


def read(executor, **kw) -> LogChunk:
    return executor.read_logs(1, **kw)


def test_tail_default_and_omitted_count(executor, job_dir):
    (job_dir / "stdout").write_text("".join(f"line {i}\n" for i in range(200)))
    chunk = read(executor, tail=50)
    assert len(chunk.lines) == 50
    assert chunk.lines[0] == "line 150" and chunk.lines[-1] == "line 199"
    assert chunk.truncated_lines == 150
    assert chunk.note and "150" in chunk.note
    assert chunk.file_truncated is False


def test_tail_none_returns_everything(executor, job_dir):
    (job_dir / "stdout").write_text("a\nb\nc")  # last line without newline
    chunk = read(executor, tail=None)
    assert chunk.lines == ("a", "b", "c") and chunk.truncated_lines == 0


def test_tail_across_many_blocks(executor, job_dir):
    big = "".join(f"{i:06d} " + "x" * 90 + "\n" for i in range(20000))  # ~1.9 MB
    (job_dir / "stdout").write_text(big)
    chunk = read(executor, tail=3)
    assert [ln[:6] for ln in chunk.lines] == ["019997", "019998", "019999"]
    assert chunk.truncated_lines == 19997


def test_stderr_stream_and_missing_file(executor, job_dir):
    (job_dir / "stderr").write_text("boom\n")
    assert read(executor, stream="stderr").lines == ("boom",)
    assert read(executor, stream="stdout").lines == ()  # no stdout file yet


def test_grep_filters_before_tail(executor, job_dir):
    (job_dir / "stdout").write_text(
        "".join(f"step {i} loss {i}\n" if i % 10 == 0 else f"noise {i}\n" for i in range(100))
    )
    chunk = read(executor, grep=r"^step", tail=3)
    assert chunk.lines == ("step 70 loss 70", "step 80 loss 80", "step 90 loss 90")
    assert chunk.truncated_lines == 7  # 10 matches, 3 returned


def test_grep_invalid_regex_falls_back_to_literal(executor, job_dir):
    (job_dir / "stdout").write_text("a(b\nplain\n")
    assert read(executor, grep="a(b").lines == ("a(b",)


def test_progress_bar_collapsed_unless_raw(executor, job_dir):
    bar = "10%|#     |\r50%|###   |\r100%|######|"
    (job_dir / "stdout").write_text(f"start\n{bar}\ndone\n")
    assert read(executor).lines == ("start", "100%|######|", "done")
    raw = read(executor, raw=True).lines
    assert raw[1] == bar


def test_crlf_lines_are_clean(executor, job_dir):
    (job_dir / "stdout").write_bytes(b"one\r\ntwo\r\n")
    assert read(executor).lines == ("one", "two")


def test_long_lines_are_cut(executor, job_dir):
    (job_dir / "stdout").write_text("y" * 5000 + "\nshort\n")
    chunk = read(executor)
    assert len(chunk.lines[0]) < 2100 and chunk.lines[0].startswith("y" * 2000)
    assert "3000 more chars cut" in chunk.lines[0]
    assert chunk.lines[1] == "short"
    assert len(read(executor, raw=True).lines[0]) == 5000


def test_invalid_utf8_does_not_crash(executor, job_dir):
    (job_dir / "stdout").write_bytes(b"ok \xff\xfe bytes\n")
    assert read(executor).lines[0].startswith("ok ")


def test_truncated_marker_reported(executor, job_dir):
    (job_dir / "stdout").write_text("tail of a big log\n")
    (job_dir / "stdout.truncated").write_text("")
    assert read(executor).file_truncated is True
    assert read(executor, stream="stderr").file_truncated is False


def test_logs_unknown_job_raises_not_found(executor):
    with pytest.raises(GpuqError) as ei:
        executor.read_logs(404)
    assert ei.value.code == ErrorCode.JOB_NOT_FOUND


def test_logs_transport_failure_raises_unreachable():
    ex = RemoteExecutor("h", "h", str(AGENT), transport=FailingTransport())
    with pytest.raises(GpuqError) as ei:
        ex.read_logs(1)
    assert ei.value.code == ErrorCode.HOST_UNREACHABLE


# ------------------------------------------------------------------ SshTransport argv


def test_ssh_argv_construction():
    t = SshTransport("rtx5090")
    argv = t.build_argv(
        ["python3", "~/.local/share/gpuq/agent/gpuq_agent.py", "status", "--job-id", "7"]
    )
    assert argv[0] == "ssh"
    assert argv[1 : 1 + len(SSH_OPTIONS)] == list(SSH_OPTIONS)
    opts = " ".join(SSH_OPTIONS)
    for required in (
        "BatchMode=yes",
        "ConnectTimeout=5",
        "ControlMaster=auto",
        "ControlPath=~/.ssh/gpuq-%r@%h:%p",
        "ControlPersist=10m",
    ):
        assert required in opts
    assert argv[-2] == "rtx5090"
    # one remote command string; ~ stays expandable, everything else is quoted
    assert argv[-1] == "python3 ~/.local/share/gpuq/agent/gpuq_agent.py status --job-id 7"


def test_ssh_remote_command_quotes_hostile_arguments():
    t = SshTransport("h")
    nasty = "a b; rm -rf / $(x) 'q'"
    cmd = t.build_argv(["python3", "~/a b/agent.py", "logs", f"--grep={nasty}"])[-1]
    assert cmd.startswith("python3 ~/'a b/agent.py' logs ")
    parts = shlex.split(cmd.replace("~/'a b/agent.py'", "AGENT"))
    assert parts == ["python3", "AGENT", "logs", f"--grep={nasty}"]


def test_ssh_failure_exit_255_is_transport_error(monkeypatch):
    import subprocess

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 255, b"", b"ssh: connect to host x: refused\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(TransportError, match="refused"):
        SshTransport("x").run(["python3", "a"], None, 5)


def test_ssh_timeout_is_transport_error(monkeypatch):
    import subprocess

    def fake_run(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(TransportError, match="timed out"):
        SshTransport("x").run(["python3", "a"], b"in", 1)


def test_ssh_run_passes_stdin_not_argv(monkeypatch):
    import subprocess

    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return subprocess.CompletedProcess(cmd, 0, b"{}", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc, out, _ = SshTransport("x").run(["python3", "a", "launch"], b"SECRET", 5)
    assert (rc, out) == (0, b"{}")
    assert seen["kw"]["input"] == b"SECRET"
    assert all("SECRET" not in c for c in seen["cmd"])


# ------------------------------------------------------------------ agent CLI behaviour


def test_agent_errors_are_single_json_objects(agent_cli):
    rc, d = agent_cli("nonsense")
    assert rc != 0 and d["error"]["code"] == "USAGE"
    rc, d = agent_cli("launch", "--job-id", "1", stdin=b"not json")
    assert rc != 0 and d["error"]["code"] == "USAGE"
    rc, d = agent_cli("launch", "--job-id", "1", stdin=b'{"command": []}')
    assert rc != 0 and d["error"]["code"] == "USAGE"
    rc, d = agent_cli("cleanup")
    assert rc != 0 and d["error"]["code"] == "USAGE"


def test_agent_imports_jobdir_from_its_own_directory(tmp_path):
    import json
    import shutil
    import subprocess
    import sys

    from gpuq.contracts import jobdir

    shutil.copy(AGENT, tmp_path / "gpuq_agent.py")
    shutil.copy(jobdir.__file__, tmp_path / "jobdir.py")
    p = subprocess.run(
        [sys.executable, str(tmp_path / "gpuq_agent.py"), "version"],
        capture_output=True,
        cwd=tmp_path,
    )
    data = json.loads(p.stdout)
    assert data["jobdir_file"] == str(tmp_path / "jobdir.py")
    assert data["shim"] == str(tmp_path / "shim.py") and data["shim_present"] is False
