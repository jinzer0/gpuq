"""Every command against the fake IPC daemon: text output, --json output, request args."""

# ruff: noqa: E501 - canned data literals

from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace

import pytest
from cli_fake_daemon import job, status_data

from gpuq.contracts.errors import ErrorCode, GpuqError

SUBMIT_RESULT = {
    "job_id": 1001,
    "state": "RUNNING",
    "project": "work",
    "name": "exp1",
    "estimated_peak_vram_mib": 40960,
    "reserved_vram_mib": 45056,
    "gpus": 1,
    "started": True,
    "assigned_gpus": ["local:1"],
    "queued_reason": None,
}
QUEUED_RESULT = {
    **SUBMIT_RESULT,
    "job_id": 1002,
    "state": "PENDING",
    "started": False,
    "assigned_gpus": [],
    "queued_reason": "no GPU has 66.0G free",
}


# --------------------------------------------------------------------------- submit


def test_submit_started(cli, daemon):
    daemon.on("submit", SUBMIT_RESULT)
    r = cli("submit", "--vram", "40G", "--name", "exp1", "--", "python", "train.py", "--lr", "1e-3")
    assert r.code == 0
    assert r.out.splitlines()[0] == "job 1001 submitted: RUNNING on local:1"
    assert "next: gpuq wait 1001" in r.out
    args = daemon.calls("submit")[0]
    assert args["command"] == ["python", "train.py", "--lr", "1e-3"]  # verbatim, incl. options
    assert args["vram_mib"] == 40 * 1024 and args["vram_auto"] is False
    assert args["name"] == "exp1" and args["gpus"] == 1
    assert args["retry"] == {"oom_retry": True}
    assert args["cwd"] == os.getcwd()
    assert args["env"]["GPUQ_CONFIG"]  # full environment is captured
    assert args["project"] == "work"  # cwd name (no git repo)


def test_submit_queued(cli, daemon):
    daemon.on("submit", QUEUED_RESULT)
    r = cli("submit", "--vram", "60G", "--", "python", "x.py")
    assert r.code == 0
    assert r.out.splitlines()[0] == "job 1002 queued: no GPU has 66.0G free"
    assert "gpuq explain 1002" in r.out


def test_submit_all_options(cli, daemon):
    daemon.on("submit", SUBMIT_RESULT)
    r = cli(
        "submit", "--project", "P", "--name", "N", "--gpus", "2", "--vram", "20gb", "--margin",
        "0.15", "--host", "rtx5090", "--after-ok", "1001,1002", "--urgent", "--no-retry",
        "--max-oom-retries", "3", "--idempotency-key", "K", "--profile-key", "PK", "--",
        "torchrun", "x.py",
    )  # fmt: skip
    assert r.code == 0
    a = daemon.calls("submit")[0]
    assert (a["project"], a["name"], a["gpus"], a["vram_mib"]) == ("P", "N", 2, 20 * 1024)
    assert (a["margin"], a["host"], a["after_ok"], a["urgent"]) == (
        0.15,
        "rtx5090",
        [1001, 1002],
        True,
    )
    assert a["retry"] == {"oom_retry": False, "max_oom_retries": 3}
    assert (a["idempotency_key"], a["profile_key"], a["dry_run"]) == ("K", "PK", False)


def test_submit_vram_auto(cli, daemon):
    daemon.on("submit", SUBMIT_RESULT)
    assert cli("submit", "--vram", "auto", "--", "python", "x.py").code == 0
    a = daemon.calls("submit")[0]
    assert a["vram_auto"] is True and a["vram_mib"] is None


def test_submit_dry_run_and_duplicate(cli, daemon):
    daemon.on(
        "submit", {**SUBMIT_RESULT, "job_id": None, "dry_run": True, "candidate_gpus": ["local:1"]}
    )
    r = cli("submit", "--vram", "40G", "--dry-run", "--", "python", "x.py")
    assert r.code == 0 and r.out.startswith("dry-run: would start now on local:1")
    daemon.on("submit", {**SUBMIT_RESULT, "duplicate": True})
    r = cli("submit", "--vram", "40G", "--idempotency-key", "k", "--", "python", "x.py")
    assert "already submitted" in r.out.splitlines()[0]


def test_submit_json(cli, daemon):
    daemon.on("submit", QUEUED_RESULT)
    r = cli("submit", "--vram", "40G", "--json", "--", "python", "x.py")
    d = json.loads(r.out)  # stdout is exactly one JSON document
    assert d["schema_version"] == 1 and d["job_id"] == 1002
    assert d["reserved_vram_h"] == "44.0G" and d["estimated_peak_vram_h"] == "40.0G"
    assert d["reserved_vram_mib"] == 45056  # exact value kept


def test_gpuq_output_env_json(cli, daemon, monkeypatch):
    monkeypatch.setenv("GPUQ_OUTPUT", "json")
    daemon.on("submit", SUBMIT_RESULT)
    r = cli("submit", "--vram", "40G", "--", "python", "x.py")
    assert json.loads(r.out)["job_id"] == 1001
    daemon.on("jobs", {"jobs": [job()]})
    assert json.loads(cli("jobs").out)["jobs"][0]["reserved_h"] == "44.0G"


def test_submit_project_from_git(cli, daemon, cli_env):
    repo = cli_env.tmp / "my-repo"
    (repo / "sub").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x"],
        cwd=repo, check=True,
    )  # fmt: skip
    (repo / "dirty.txt").write_text("x")
    daemon.on("submit", SUBMIT_RESULT)
    os.chdir(repo / "sub")
    assert cli("submit", "--vram", "1G", "--", "true").code == 0
    a = daemon.calls("submit")[0]
    assert a["project"] == "my-repo"
    assert len(a["git_head"]) == 40 and a["git_dirty"] is True


def test_submit_missing_command(cli, daemon):
    r = cli("submit", "--vram", "40G")
    assert r.code == 3 and r.out == ""
    assert "error[MISSING_COMMAND]" in r.err
    assert "gpuq submit --vram 40G -- python train.py" in r.err
    r = cli("submit", "--vram", "40G", "python", "train.py")  # forgot `--`
    assert r.code == 3 and "error[MISSING_COMMAND]" in r.err
    assert "-- python train.py" in r.err and "forget" in r.err
    r = cli("submit", "--vram", "40G", "--")  # empty command
    assert r.code == 3 and "MISSING_COMMAND" in r.err
    assert not daemon.calls("submit")


def test_submit_missing_command_json(cli):
    r = cli("submit", "--vram", "40G", "--json")
    assert r.code == 3
    e = json.loads(r.out)["error"]
    assert e["code"] == "MISSING_COMMAND" and "--" in e["hint"]


@pytest.mark.parametrize("bad", ["40", "lots", "4X", "-1G"])
def test_invalid_vram(cli, daemon, bad):
    r = cli("submit", "--vram", bad, "--", "python", "x.py")
    assert r.code == 3
    assert "error[INVALID_VRAM]" in r.err and "hint:" in r.err and "40G" in r.err
    assert not daemon.calls("submit")


def test_vram_required(cli, daemon):
    r = cli("submit", "--", "python", "x.py")
    assert r.code == 3 and "--vram is required" in r.err and "hint:" in r.err


def test_invalid_timeout_and_after_ok(cli, daemon):
    r = cli("wait", "5", "--timeout", "10")
    assert r.code == 3 and "error[INVALID_DURATION]" in r.err and "hint:" in r.err
    r = cli("submit", "--vram", "1G", "--after-ok", "abc", "--", "x")
    assert r.code == 3 and "hint:" in r.err


def test_submit_daemon_error_passthrough(cli, daemon):
    def boom(_a):
        raise GpuqError(
            ErrorCode.VRAM_EXCEEDS_CAPACITY,
            "66.0G exceeds the largest GPU (44.0G)",
            hint="lower --vram",
        )

    daemon.on("submit", boom)
    r = cli("submit", "--vram", "66G", "--", "python", "x.py")
    assert r.code == 3
    assert r.err.splitlines() == [
        "error[VRAM_EXCEEDS_CAPACITY]: 66.0G exceeds the largest GPU (44.0G)",
        "hint: lower --vram",
    ]


# --------------------------------------------------------------------------- status / lists


def test_status_text_and_json(cli, daemon):
    r = cli("status")
    assert r.code == 0
    first = r.out.splitlines()[0]
    assert first.startswith("daemon running:") and "2 GPU(s)" in first and "2 running" in first
    assert "local:1" in r.out and "local:2" in r.out and "draining for job 1002" in r.out
    assert "21.0G" not in r.out or "EFF_FREE" in r.out
    assert daemon.calls("status")[0]["project"] == "work"
    d = json.loads(cli("status", "--json").out)
    assert d["gpus"][0]["effective_free_h"] == "20.5G" and d["schema_version"] == 1


def test_status_project_focus(cli, daemon):
    r = cli("status", "--project", "protein")
    assert "project 'protein': 2 running, 1 pending, 0 blocked" in r.out


def test_status_watch_json_ndjson(cli, daemon, monkeypatch):
    import gpuq.cli as c

    n = {"i": 0}

    def fake_sleep(_s):
        n["i"] += 1
        if n["i"] >= 2:
            raise KeyboardInterrupt

    # patch only the watch loop's sleep: ``c.time`` is the global time module, and
    # subprocess.run(timeout=...) (git in default_project) also calls time.sleep
    monkeypatch.setattr(c, "time", SimpleNamespace(sleep=fake_sleep))
    r = cli("status", "--watch", "--json")
    lines = r.out.splitlines()
    assert r.code == 0 and len(lines) == 2
    assert all(json.loads(x)["daemon"]["pid"] == 4242 for x in lines)


def test_interrupt_outside_handled_loops_exits_130(cli, monkeypatch):
    import gpuq.cli as c

    def boom(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(c, "default_project", boom)
    r = cli("status", "--json")
    assert r.code == 130 and "interrupted" in r.err


def test_status_watch_needs_tty(cli, daemon):
    r = cli("status", "--watch")  # captured stdout is not a TTY
    assert r.code == 3 and "hint:" in r.err


def test_queue_jobs_history(cli, daemon):
    rows = [job(1001, "RUNNING"), job(1002, "PENDING", waiting_s=7980.0, runtime_s=None)]
    daemon.on("queue", {"jobs": rows[1:]})
    daemon.on("jobs", {"jobs": rows, "total": 120})
    daemon.on("history", {"jobs": [job(1000, "COMPLETED", runtime_s=3720.0)]})
    r = cli("queue")
    assert r.out.splitlines()[0] == "1 job(s): 1 PENDING" and "wait 2h13m" in r.out
    r = cli("jobs", "--project", "protein", "--state", "running,pending")
    assert daemon.calls("jobs")[0] == {
        "limit": 50,
        "project": "protein",
        "states": ["RUNNING", "PENDING"],
    }
    assert r.out.splitlines()[0].startswith("2 of 120 job(s)")
    assert "... 118 more (gpuq jobs --limit 500)" in r.out
    r = cli("history", "--since", "24h", "-n", "5")
    assert daemon.calls("history")[0] == {"limit": 5, "since_s": 86400.0}
    assert "COMPLETED" in r.out and "1h02m" in r.out


def test_empty_results_are_explicit(cli, daemon):
    daemon.on("queue", {"jobs": []})
    daemon.on("jobs", {"jobs": []})
    daemon.on("history", {"jobs": []})
    daemon.on("profiles", {"profiles": []})
    assert cli("queue", "--project", "X").out == "no pending jobs for project 'X'\n"
    assert cli("jobs", "--state", "OOM").out == "no oom jobs\n"
    assert cli("history").out.startswith("no finished jobs")
    assert cli("profiles").out.startswith("no profiles")


def test_jobs_bad_state_suggests(cli, daemon):
    r = cli("jobs", "--state", "RUNING")
    assert r.code == 3 and "Did you mean RUNNING" in r.err


def test_profiles(cli, daemon):
    daemon.on(
        "profiles",
        {"profiles": [{"project": "p", "profile_key": "exp", "gpu_model": "B200", "gpu_count": 1,
                       "peak_vram_mib": 39000, "successful_runs": 3, "oom_count": 0}]},
    )  # fmt: skip
    r = cli("profiles", "--project", "p")
    assert r.out.splitlines()[0] == "1 profile(s)" and "38.1G" in r.out
    assert json.loads(cli("profiles", "--json").out)["profiles"][0]["peak_vram_h"] == "38.1G"


# --------------------------------------------------------------------------- per job


def test_show_completed_with_peak(cli, daemon):
    j = job(
        1001, "COMPLETED", exit_code=0, runtime_s=3720.0, finished_at="2026-12-07T10:03:00Z",
        peak_vs_declared={"peak_mib": 39117, "declared_mib": 40960, "ratio": 0.955},
    )  # fmt: skip
    daemon.on("show", j)
    r = cli("show", "1001")
    assert r.out.splitlines()[0] == "job 1001 COMPLETED in 1h02m, peak 38.2G / declared 40.0G (96%)"
    assert "gpuq show 1001 --full" in r.out
    assert daemon.calls("show")[0] == {"job_id": 1001, "full": False}
    r = cli("show", "1001", "--full")
    assert daemon.calls("show")[1]["full"] is True


def test_show_failed_oom(cli, daemon):
    j = job(
        7, "OOM", exit_code=1, runtime_s=100.0,
        oom={"detected": True, "observed_peak_mib": 40000, "reserved_mib": 45056,
             "auto_retried": True, "retries_left": 0,
             "excerpt": ["torch.OutOfMemoryError: CUDA out of memory"],
             "suggested_retry": "gpuq retry 7 --vram 56G"},
        stderr_tail=["Traceback ...", "torch.OutOfMemoryError"],
    )  # fmt: skip
    daemon.on("show", j)
    r = cli("show", "7")
    assert r.out.splitlines()[0].startswith("job 7 OOM (exit code 1)")
    assert "oom: observed peak 39.1G (lower bound)" in r.out
    assert "next: gpuq retry 7 --vram 56G" in r.out and "stderr (last lines):" in r.out
    assert (
        json.loads(cli("show", "7", "--json").out)["oom"]["suggested_retry"]
        == "gpuq retry 7 --vram 56G"
    )


def test_show_overdeclared_hint(cli, daemon):
    daemon.on("show", job(5, "COMPLETED", peak_vs_declared={
        "peak_mib": 10240, "declared_mib": 40960, "ratio": 0.25, "suggested_vram_mib": 12288}))  # fmt: skip
    assert "next time use --vram 12G" in cli("show", "5").out


def test_job_not_found(cli, daemon):
    def nf(_a):
        raise GpuqError(ErrorCode.JOB_NOT_FOUND, "no job 999")

    daemon.on("show", nf)
    r = cli("show", "999")
    assert r.code == 4 and r.err.splitlines()[0] == "error[JOB_NOT_FOUND]: no job 999"
    assert r.err.splitlines()[1].startswith("hint: ")  # default hint is filled in
    j = json.loads(cli("show", "999", "--json").out)
    assert j["error"]["code"] == "JOB_NOT_FOUND" and j["error"]["hint"]


def test_logs(cli, daemon):
    daemon.on("logs", {"job_id": 5, "stream": "stderr", "lines": ["a", "b"], "truncated_lines": 1238,
                       "file_truncated": False, "note": None})  # fmt: skip
    r = cli("logs", "5", "--grep", "x", "--stderr", "--raw", "-n", "2")
    assert daemon.calls("logs")[0] == {
        "job_id": 5, "stream": "stderr", "tail": 2, "grep": "x", "raw": True, "follow": False,
    }  # fmt: skip
    assert r.out.splitlines() == [
        "... 1,238 earlier lines not shown (gpuq logs 5 --tail 1240 --stderr)", "a", "b",
    ]  # fmt: skip
    daemon.on("logs", {"job_id": 5, "stream": "stdout", "lines": [], "truncated_lines": 0,
                       "file_truncated": False, "note": None})  # fmt: skip
    assert cli("logs", "5").out == "no stdout output for job 5\n"
    assert daemon.calls("logs")[1]["tail"] == 50  # default


def test_logs_from_remote_agent_does_not_repeat_the_omitted_count(cli, daemon):
    # the remote agent also writes "... N earlier lines omitted" into its note (seen live)
    daemon.on("logs", {"job_id": 10, "stream": "stdout", "lines": ["tick 17", "done"],
                       "truncated_lines": 16, "file_truncated": False,
                       "note": "... 16 earlier lines omitted"})  # fmt: skip
    assert cli("logs", "10", "-n", "2").out.splitlines() == [
        "... 16 earlier lines not shown (gpuq logs 10 --tail 18)", "tick 17", "done",
    ]  # fmt: skip
    daemon.on("logs", {"job_id": 10, "stream": "stdout", "lines": ["x"], "truncated_lines": 3,
                       "file_truncated": False,
                       "note": "... 3 earlier lines omitted; searched only the last 64 MiB"})  # fmt: skip
    assert cli("logs", "10", "-n", "1").out.splitlines()[1] == "... searched only the last 64 MiB"


def test_logs_follow(cli, daemon):
    def follow(_a):
        yield {"lines": ["one", "two"]}
        yield {"lines": ["three"]}
        return {"job_id": 5, "stream": "stdout", "lines": [], "truncated_lines": 0,
                "file_truncated": False, "note": None}  # fmt: skip

    daemon.on("logs", follow)
    r = cli("logs", "5", "-f")
    assert r.code == 0 and r.out.splitlines() == ["one", "two", "three"]
    lines = cli("logs", "5", "--follow", "--json").out.splitlines()
    assert [json.loads(x)["lines"] for x in lines] == [["one", "two"], ["three"]]


def test_cancel(cli, daemon):
    daemon.on("cancel", lambda a: {"cancelled": [a["job_id"]] if a["job_id"] != 2 else [],
                                   "already_finished": [2] if a["job_id"] == 2 else []})  # fmt: skip
    r = cli("cancel", "1", "2")
    assert r.out.splitlines() == ["cancelled: 1", "already finished (nothing to do): 2"]
    daemon.on("cancel", {"cancelled": [3, 4], "already_finished": []})
    r = cli("cancel", "--project", "P", "--all")
    assert daemon.calls("cancel")[-1] == {"job_id": None, "project": "P", "all": True}
    assert r.out == "cancelled: 3, 4\n"
    daemon.on("cancel", {"cancelled": [], "already_finished": []})
    assert cli("cancel", "--project", "P", "--all").out.startswith("nothing to cancel")


def test_cancel_needs_explicit_scope(cli, daemon):
    for argv in (["cancel"], ["cancel", "--all"], ["cancel", "5", "--all", "--project", "P"]):
        r = cli(*argv)
        assert r.code == 3 and "hint:" in r.err
    assert not daemon.calls("cancel")


def test_retry_urgent_explain(cli, daemon):
    daemon.on("retry", {"job_id": 7, "state": "PENDING", "reserved_vram_mib": 57344})
    r = cli("retry", "7", "--vram", "56G")
    assert daemon.calls("retry")[0] == {"job_id": 7, "vram_mib": 56 * 1024}
    assert r.out.splitlines()[0] == "job 7 re-queued: PENDING"
    daemon.on("urgent", {"job_id": 8, "state": "PENDING", "urgent": True})
    assert cli("urgent", "8").out.splitlines()[0] == "job 8 marked urgent: PENDING"
    daemon.on(
        "explain",
        {"job_id": 1024, "state": "PENDING", "waiting_s": 7980.0,
         "summary": "needs 66.0G reserved on 1 GPU",
         "gpus": [
             {"gpu": "local:1", "effective_free_mib": 23962, "needed_mib": 67584, "short_by_mib": 43622, "reason": None},
             {"gpu": "rtx5090:0", "effective_free_mib": 0, "needed_mib": 67584, "short_by_mib": 67584,
              "reason": "not enabled for project 'protein'"}],
         "notes": ["will start automatically when space frees up; drain kicks in after 6h"]},
    )  # fmt: skip
    r = cli("explain", "1024")
    assert r.out.splitlines()[0] == "job 1024 PENDING 2h13m: needs 66.0G reserved on 1 GPU"
    assert "local:1    effective free 23.4G   (short by 42.6G)" in r.out
    assert "rtx5090:0  not enabled for project 'protein'" in r.out
    assert r.out.splitlines()[-1].startswith("will start automatically")
    # the real daemon sends a full headline; it must not be prefixed twice (seen live)
    daemon.on("explain", {"job_id": 8, "state": "PENDING", "waiting_s": 445.0,
                          "summary": "job 8 PENDING 7m25s: needs 19.8G reserved on 1 GPU",
                          "gpus": [], "notes": []})  # fmt: skip
    assert cli("explain", "8").out.splitlines()[0] == (
        "job 8 PENDING 7m25s: needs 19.8G reserved on 1 GPU"
    )


# --------------------------------------------------------------------------- doctor / daemon


def test_doctor(cli, daemon):
    daemon.on("doctor", {"checks": [{"name": "nvml", "level": "ok", "message": "2 GPUs"},
                                    {"name": "rtx5090", "level": "warn", "message": "slow ssh",
                                     "hint": "check ssh"}]})  # fmt: skip
    r = cli("doctor")
    assert r.code == 0
    assert (
        r.out.splitlines()[0] == "doctor: 0 error(s), 2 warning(s)"
        or "warning" in r.out.splitlines()[0]
    )
    assert "agent-block" in r.out  # local check of the cwd project's CLAUDE.md/AGENTS.md
    assert "hint: run: gpuq agent-setup" in r.out
    d = json.loads(cli("doctor", "--json").out)
    assert d["ok"] is True and {c["name"] for c in d["checks"]} >= {"config", "socket", "nvml"}


def test_doctor_daemon_down(cli):
    r = cli("doctor")
    assert r.code == 5
    assert "ERROR daemon" in r.out and "hint: start it with: gpuq daemon start" in r.out


def test_daemon_status_start_stop(cli, daemon, cli_env):
    info = status_data()["daemon"]
    daemon.on("daemon_status", info)
    r = cli("daemon", "status")
    assert r.code == 0 and r.out.splitlines()[0] == "daemon running" and "pid" in r.out
    r = cli("daemon", "start")
    assert r.out.splitlines()[0] == "daemon already running"
    assert cli_env.autostart_calls == []
    daemon.on("daemon_stop", {})
    r = cli("daemon", "stop")  # stop() stub returns False -> reported, exit 5
    assert r.code == 5


def test_daemon_status_down(cli):
    r = cli("daemon", "status")
    assert r.code == 5 and r.out == "daemon: not running\n" and "hint: start it with" in r.err
    d = json.loads(cli("daemon", "status", "--json").out)
    assert d["running"] is False


def test_daemon_start_failure(cli):
    r = cli("daemon", "start")
    assert r.code == 5 and "error[DAEMON_UNAVAILABLE]" in r.err and "hint:" in r.err


def test_doctor_reports_missing_hosts(cli, cli_env):
    cli_env.cfg.write_text("storage:\n  socket: " + cli_env.sock + "\n")  # no hosts
    r = cli("doctor", "--json")
    checks = {c["name"]: c for c in json.loads(r.out)["checks"]}
    assert checks["hosts"]["level"] == "error" and "configs/example.yaml" in checks["hosts"]["hint"]


def test_doctor_warns_when_daemon_has_no_systemd_service(cli):
    # the test session disables the service (GPUQ_SYSTEMD=0): doctor says so
    checks = {c["name"]: c for c in json.loads(cli("doctor", "--json").out)["checks"]}
    assert checks["daemon_service"]["level"] == "warn"
    assert "GPUQ_SYSTEMD" in checks["daemon_service"]["message"]
