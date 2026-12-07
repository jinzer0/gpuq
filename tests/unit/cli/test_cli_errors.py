"""Error contract: code + hint on every error, exit codes, ANSI, no prompts, Did you mean."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest
from cli_fake_daemon import job, status_data

from gpuq.contracts.errors import ErrorCode, GpuqError, exit_code_for
from gpuq.ui.output import DEFAULT_HINTS, render_error

ANSI = re.compile(r"\x1b\[")


def test_daemon_unavailable_path_with_hint(cli, cli_env, tmp_path):
    r = cli("show", "5")  # no daemon listening; ensure_running fails (monkeypatched)
    assert r.code == 5 and r.out == ""
    lines = r.err.splitlines()
    assert lines[0].startswith("error[DAEMON_UNAVAILABLE]: cannot reach the gpuq daemon")
    assert lines[1] == f"hint: start it with: gpuq daemon start (log: {tmp_path / 'daemon.log'})"
    assert cli_env.autostart_calls == ["ensure_running"]  # tried exactly once


def test_daemon_unavailable_json(cli):
    r = cli("jobs", "--json")
    assert r.code == 5 and r.err == ""
    e = json.loads(r.out)["error"]
    assert e["code"] == "DAEMON_UNAVAILABLE" and e["hint"].startswith(
        "start it with: gpuq daemon start"
    )


def test_autostart_success_retries_connect(cli, cli_env, monkeypatch):
    """ensure_running that really brings a (fake) daemon up -> request succeeds."""
    from cli_fake_daemon import FakeDaemon

    import gpuq.daemon

    fake = FakeDaemon(cli_env.sock)
    fake.on("show", job(5, "RUNNING"))
    started: list[bool] = []

    def ensure(config, timeout_s=10.0):
        started.append(True)
        fake.start()
        return True

    monkeypatch.setattr(gpuq.daemon, "ensure_running", ensure)
    try:
        r = cli("show", "5")
        assert r.code == 0 and "job 5 RUNNING" in r.out and started == [True]
    finally:
        fake.stop()


def test_ensure_running_returning_false_is_unavailable(cli, monkeypatch):
    import gpuq.daemon

    monkeypatch.setattr(gpuq.daemon, "ensure_running", lambda c, t=10.0: False)
    assert cli("queue").code == 5


@pytest.mark.parametrize("code", list(ErrorCode))
def test_every_error_code_renders_hint_and_exit_code(code, capsys):
    rc = render_error(GpuqError(code, "boom"), as_json=False)
    err = capsys.readouterr().err.splitlines()
    assert err[0] == f"error[{code.value}]: boom"
    assert err[1].startswith("hint: ") and len(err[1]) > 8
    assert rc == int(exit_code_for(code))
    assert code in DEFAULT_HINTS  # none falls back to the generic hint


def test_daemon_error_without_hint_gets_one(cli, daemon):
    def nohint(_a):
        raise GpuqError(ErrorCode.UNKNOWN_HOST, "unknown host 'x'")

    daemon.on("submit", nohint)
    r = cli("submit", "--vram", "1G", "--host", "x", "--", "true")
    assert r.code == 4 and "hint: see configured hosts" in r.err


@pytest.mark.parametrize(
    ("code", "exit_code"),
    [
        (ErrorCode.INVALID_STATE, 3),
        (ErrorCode.JOB_NOT_FOUND, 4),
        (ErrorCode.UNKNOWN_DEPENDENCY, 4),
        (ErrorCode.HOST_UNREACHABLE, 5),
        (ErrorCode.INTERNAL, 5),
    ],
)
def test_exit_codes_from_daemon_errors(cli, daemon, code, exit_code):
    def boom(_a):
        raise GpuqError(code, "x")

    daemon.on("retry", boom)
    assert cli("retry", "1").code == exit_code


def test_did_you_mean_command_option_state(cli, daemon):
    r = cli("sumbit", "--vram", "1G", "--", "x")
    assert r.code == 3 and "Did you mean: submit" in r.err
    r = cli("logs", "1", "--tial", "5")
    assert r.code == 3 and "Did you mean --tail" in r.err and "hint:" in r.err
    r = cli("daemon", "strat")
    assert r.code == 3 and "Did you mean" in r.err


def test_usage_errors_have_hint_and_exit_3(cli, daemon):
    for argv in (
        ["logs"],  # missing argument
        ["logs", "x"],  # bad type
        ["submit", "--gpus", "0", "--vram", "1G", "--", "x"],
        ["status", "--nope"],
        ["daemon"],
    ):
        r = cli(*argv)
        assert r.code == 3, argv
        assert r.err.startswith("error[USAGE]") and "\nhint: " in r.err, argv
        assert r.out == ""


def test_errors_json_on_stdout_only(cli, daemon):
    r = cli("logs", "x", "--json")
    assert r.code == 3 and r.err == ""
    assert json.loads(r.out)["error"]["code"] == "USAGE"


def test_internal_error_is_reported_not_traceback(cli, daemon, monkeypatch):
    import gpuq.cli as c

    monkeypatch.setattr(c.t, "render_status", lambda *a, **k: 1 / 0)
    r = cli("status")
    assert r.code == 5 and "error[INTERNAL]" in r.err and "hint:" in r.err
    assert "Traceback" not in r.text


def test_config_error(cli, cli_env):
    cli_env.cfg.write_text("storage: [not, a, mapping")
    r = cli("status")
    assert r.code == 5 and "error[CONFIG_ERROR]" in r.err and "hint:" in r.err


# --------------------------------------------------------------------------- ANSI / stdin


def test_no_ansi_in_any_text_output(cli, daemon):
    daemon.on("jobs", {"jobs": [job()]})
    daemon.on("show", job(1, "FAILED", exit_code=1, stderr_tail=["x"]))
    for argv in (["status"], ["jobs"], ["show", "1"], ["help"], ["help", "submit"], ["doctor"]):
        r = cli(*argv)
        assert not ANSI.search(r.text), argv
    assert not ANSI.search(cli("show", "999999", "--bogus").text)


def _subprocess_env(cli_env):
    env = dict(os.environ)
    env["GPUQ_CONFIG"] = str(cli_env.cfg)
    env["TERM"] = "xterm-256color"
    env.pop("GPUQ_OUTPUT", None)
    return env


def test_subprocess_closed_stdin_no_prompt_no_ansi(cli_env, daemon):
    """Real process, stdin closed: nothing may block or read it; piped stdout has no ANSI."""
    daemon.on(
        "submit", {"job_id": 1, "state": "RUNNING", "assigned_gpus": ["local:1"], "started": True}
    )
    daemon.on("cancel", {"cancelled": [1], "already_finished": []})
    cmds = [
        [],
        ["status"],
        ["help", "submit"],
        ["submit", "--vram", "1G", "--", "true"],
        ["cancel", "1"],
        ["submit"],  # error path
        ["wait", "abc"],
    ]
    for argv in cmds:
        p = subprocess.run(
            [sys.executable, "-m", "gpuq.cli", *argv],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            env=_subprocess_env(cli_env),
        )
        assert not ANSI.search(p.stdout + p.stderr), argv
        assert p.returncode in (0, 3), (argv, p.returncode, p.stderr)
    p = subprocess.run(
        [sys.executable, "-m", "gpuq.cli", "submit", "--vram", "1G", "--", "true"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        env=_subprocess_env(cli_env),
    )
    assert p.stdout.splitlines()[0] == "job 1 submitted: RUNNING on local:1"


def test_subprocess_stdin_closed_fd(cli_env, daemon):
    """stdin literally closed (fd 0 closed) must not matter either."""
    code = "import os, sys; os.close(0); from gpuq.cli import run; sys.exit(run(['status']))"
    p = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subprocess_env(cli_env),
    )
    assert p.returncode == 0 and p.stdout.startswith("daemon running")


def test_status_data_not_mutated_shape():
    assert status_data()["gpus"]  # sanity for the shared canned data
