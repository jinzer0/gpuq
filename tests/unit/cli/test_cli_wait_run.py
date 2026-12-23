"""wait / run semantics: exit codes, timeouts, Ctrl-C never cancels."""

# ruff: noqa: E501 - canned data literals

from __future__ import annotations

import json

import pytest

import gpuq.cli as cli_mod

SUBMIT = {
    "job_id": 1005,
    "state": "RUNNING",
    "project": "work",
    "started": True,
    "assigned_gpus": ["local:1"],
    "reserved_vram_mib": 5000,
}


def res(job_id: int, state: str, exit_code: int | None = 0, summary: str | None = None):
    return {
        "job_id": job_id,
        "state": state,
        "exit_code": exit_code,
        "summary": summary or f"job {job_id} {state} in 5s",
    }


@pytest.mark.parametrize(
    ("state", "code"),
    [
        ("COMPLETED", 0),
        ("FAILED", 1),
        ("OOM", 1),
        ("CANCELLED", 1),
        ("DEPENDENCY_FAILED", 1),
    ],
)
def test_wait_exit_codes(cli, daemon, state, code):
    daemon.on("wait", {"results": [res(1001, state)], "timed_out": False})
    r = cli("wait", "1001")
    assert r.code == code
    assert r.out.splitlines()[0] == f"job 1001 {state} in 5s"
    if code:
        assert "next: gpuq show 1001" in r.out


def test_wait_timeout_exit_2(cli, daemon):
    daemon.on("wait", {"results": [res(1001, "RUNNING", None)], "timed_out": True})
    r = cli("wait", "1001", "--timeout", "30m")
    assert r.code == 2
    assert daemon.calls("wait")[0]["timeout_s"] == 1800.0
    assert (
        r.out.splitlines()[0] == "timeout after 30m00s: 1 of 1 job(s) still running (not cancelled)"
    )
    assert "next: gpuq wait 1001" in r.out
    assert not daemon.calls("cancel")


def test_wait_multiple_and_any(cli, daemon):
    daemon.on(
        "wait",
        {"results": [res(1, "COMPLETED"), res(2, "FAILED", 1)], "timed_out": False},
    )
    r = cli("wait", "1", "2")
    assert r.code == 1 and r.out.splitlines()[0] == "2 jobs: 1 COMPLETED, 1 FAILED"
    assert daemon.calls("wait")[0] == {"job_ids": [1, 2], "any": False, "timeout_s": None}
    daemon.on(
        "wait", {"results": [res(1, "COMPLETED"), res(2, "RUNNING", None)], "timed_out": False}
    )
    r = cli("wait", "1", "2", "--any")
    assert r.code == 0 and daemon.calls("wait")[1]["any"] is True


def test_wait_json_and_progress(cli, daemon):
    def w(_a):
        yield {"job_id": 1001, "state": "RUNNING"}
        return {"results": [res(1001, "COMPLETED")], "timed_out": False}

    daemon.on("wait", w)
    r = cli("wait", "1001", "--json")
    d = json.loads(r.out)  # single document: events are not mixed in by default
    assert d["exit_code"] == 0 and d["results"][0]["state"] == "COMPLETED"
    r = cli("wait", "1001", "--progress")
    assert "job 1001: RUNNING" in r.err and r.code == 0
    lines = cli("wait", "1001", "--progress", "--json").out.splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["event"] == "state" and json.loads(lines[0])["state"] == "RUNNING"
    assert json.loads(lines[-1])["exit_code"] == 0


def test_wait_unknown_job_exit_4(cli, daemon):
    from gpuq.contracts.errors import ErrorCode, GpuqError

    def nf(_a):
        raise GpuqError(ErrorCode.JOB_NOT_FOUND, "no job 9")

    daemon.on("wait", nf)
    assert cli("wait", "9").code == 4


def test_wait_ctrl_c_does_not_cancel(cli, daemon, monkeypatch):
    def interrupted(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod, "_do_wait", interrupted)
    r = cli("wait", "1001")
    assert r.code == 130 and "keep running" in r.err
    assert not daemon.calls("cancel")


# --------------------------------------------------------------------------- run


def logs_handler(a):
    if a["stream"] == "stdout":
        yield {"lines": ["hello from job"]}
        yield {"lines": ["step 1"]}
    else:
        yield {"lines": ["warn: something"]}
    return {"job_id": 1005, "stream": a["stream"], "lines": [], "truncated_lines": 0,
            "file_truncated": False, "note": None}  # fmt: skip


def test_run_completed(cli, daemon):
    daemon.on("submit", SUBMIT)
    daemon.on("logs", logs_handler)
    daemon.on(
        "wait",
        {
            "results": [res(1005, "COMPLETED", summary="job 1005 COMPLETED in 3s")],
            "timed_out": False,
        },
    )
    r = cli("run", "--vram", "4G", "--", "python", "smoke.py")
    assert r.code == 0
    assert r.out.splitlines() == ["hello from job", "step 1"]  # stdout is the job's stdout only
    assert "job 1005 submitted: RUNNING on local:1" in r.err
    assert "warn: something" in r.err and "job 1005 COMPLETED in 3s" in r.err
    assert daemon.calls("wait")[0]["timeout_s"] == 540.0  # default 9m
    assert daemon.calls("submit")[0]["command"] == ["python", "smoke.py"]
    assert not daemon.calls("cancel")


def test_run_failed_exit_1(cli, daemon):
    daemon.on("submit", SUBMIT)
    daemon.on("logs", logs_handler)
    daemon.on(
        "wait",
        {"results": [res(1005, "FAILED", 3, "job 1005 FAILED (exit code 3)")], "timed_out": False},
    )
    r = cli("run", "--vram", "4G", "--", "false")
    assert r.code == 1 and "gpuq show 1005" in r.err


def test_run_timeout_keeps_job(cli, daemon):
    daemon.on("submit", SUBMIT)
    daemon.on("logs", logs_handler)
    daemon.on("wait", {"results": [res(1005, "RUNNING", None)], "timed_out": True})
    r = cli("run", "--vram", "4G", "--timeout", "10s", "--", "sleep", "100")
    assert r.code == 2
    assert daemon.calls("wait")[0]["timeout_s"] == 10.0
    assert "job 1005 is still RUNNING and keeps running (not cancelled)" in r.err
    assert "gpuq wait 1005" in r.err
    assert not daemon.calls("cancel")


def test_run_ctrl_c_does_not_cancel(cli, daemon, monkeypatch):
    daemon.on("submit", SUBMIT)
    daemon.on("logs", logs_handler)

    def interrupted(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod, "_do_wait", interrupted)
    r = cli("run", "--vram", "4G", "--", "sleep", "100")
    assert r.code == 130
    assert "job 1005 keeps running (not cancelled)" in r.err and "gpuq wait 1005" in r.err
    assert not daemon.calls("cancel")


def test_run_queued_message_and_json(cli, daemon):
    daemon.on("submit", {**SUBMIT, "state": "PENDING", "started": False, "assigned_gpus": [],
                         "queued_reason": "no GPU has 4.0G free"})  # fmt: skip
    daemon.on("logs", logs_handler)
    daemon.on("wait", {"results": [res(1005, "COMPLETED")], "timed_out": False})
    r = cli("run", "--vram", "4G", "--json", "--", "python", "x.py")
    assert "job 1005 queued: no GPU has 4.0G free" in r.err
    d = json.loads(r.out)  # stdout only JSON even though the job printed output
    assert d["job_id"] == 1005 and d["run_exit_code"] == 0 and d["timed_out"] is False


def test_run_missing_command(cli, daemon):
    r = cli("run", "--vram", "4G")
    assert r.code == 3 and "error[MISSING_COMMAND]" in r.err and "gpuq run --vram 4G --" in r.err


def test_run_fetches_logs_when_follow_gave_nothing(cli, daemon):
    daemon.on("submit", SUBMIT)

    def empty_follow(a):
        if a.get("follow"):
            return {"job_id": 1005, "stream": a["stream"], "lines": [], "truncated_lines": 0,
                    "file_truncated": False, "note": None}  # fmt: skip
        return {"job_id": 1005, "stream": a["stream"], "lines": ["late output"] if a["stream"] == "stdout" else [],
                "truncated_lines": 0, "file_truncated": False, "note": None}  # fmt: skip

    daemon.on("logs", empty_follow)
    daemon.on("wait", {"results": [res(1005, "COMPLETED")], "timed_out": False})
    r = cli("run", "--vram", "4G", "--", "python", "x.py")
    assert r.out.splitlines() == ["late output"]


def test_wait_reconnects_when_the_daemon_restarts(cli, daemon):
    # The daemon is restarted mid-wait (upgrade, SIGTERM): the stream is cut without a final
    # message. Jobs keep running, so `gpuq wait` waits again instead of exiting 5.
    def handler(args):
        if len(daemon.calls("wait")) == 1:
            yield {"job_id": 1001, "state": "RUNNING"}
            raise OSError("daemon stopping")  # FakeDaemon closes the connection
        return {"results": [res(1001, "COMPLETED")], "timed_out": False}

    daemon.on("wait", handler)
    r = cli("wait", "1001", "--timeout", "30m")
    assert r.code == 0, r.text
    assert r.out.splitlines()[0] == "job 1001 COMPLETED in 5s"
    assert "reconnecting" in r.err
    first, second = daemon.calls("wait")
    assert first["timeout_s"] == 1800.0 and 1790 < second["timeout_s"] <= 1800.0


def test_wait_gives_up_after_repeated_connection_loss(cli, daemon):
    def handler(args):
        raise OSError("daemon stopping")
        yield  # pragma: no cover - makes this a generator

    daemon.on("wait", handler)
    r = cli("wait", "1001")
    assert r.code == 5
    assert len(daemon.calls("wait")) == cli_mod.WAIT_RECONNECTS + 1
