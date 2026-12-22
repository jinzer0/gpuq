"""ensure_running / stop with a REAL daemon subprocess on tmp paths and fake components.

The daemon subprocess is wired through ``GPUQ_WIRING=fake_wiring:build_components`` (test-only
module in tests/unit/daemon/, found via PYTHONPATH). No GPU, SSH or real executor is involved.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from gpuq import daemon as daemon_mod
from gpuq.config import load_config
from gpuq.contracts.errors import GpuqError

TESTS = Path(__file__).resolve().parent.parent
HARNESS = TESTS / "unit" / "daemon"
sys.path.insert(0, str(HARNESS))

from daemon_harness import rpc  # noqa: E402
from fakes import TEST_HOSTS  # noqa: E402


@pytest.fixture
def real_config(config, tmp_path, monkeypatch):
    s = config.storage
    cfg_file = tmp_path / "gpuq-config.yaml"
    cfg_file.write_text(
        "scheduler:\n  poll_interval_seconds: 0.2\n"
        "storage:\n"
        f"  database: {s.database}\n  jobs_dir: {s.jobs_dir}\n  socket: {s.socket}\n"
        f"  lock_file: {s.lock_file}\n  daemon_log: {s.daemon_log}\n"
        "projects: {}\n"
        f"hosts: {json.dumps(TEST_HOSTS)}\n"  # JSON is valid YAML
    )
    monkeypatch.setenv("GPUQ_CONFIG", str(cfg_file))
    monkeypatch.setenv("GPUQ_WIRING", "fake_wiring:build_components")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(TESTS), str(HARNESS), os.environ.get("PYTHONPATH", "")])
    )
    cfg = load_config()
    yield cfg
    daemon_mod.stop(cfg, 15.0)  # never leave a daemon behind


def _status(cfg):
    return rpc(str(cfg.path(cfg.storage.socket)), "daemon_status")


def _submit(cfg, **over):
    args = {
        "command": ["python", "t.py"],
        "cwd": "/tmp",
        "env": {"API_KEY": "hunter2"},
        "project": "proj",
        "vram_mib": 1024,
    }
    args.update(over)
    return rpc(str(cfg.path(cfg.storage.socket)), "submit", args)


def _wait_ready(cfg):
    deadline = time.monotonic() + 15
    while _status(cfg)["recovering"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_ensure_running_starts_detached_daemon_and_stop_stops_it(real_config):
    cfg = real_config
    sock = str(cfg.path(cfg.storage.socket))
    assert not daemon_mod.socket_connectable(sock)
    assert daemon_mod.ensure_running(cfg, 20.0) is True
    info = _status(cfg)
    assert info["pid"] != os.getpid() and info["version"]
    assert os.path.exists(cfg.path(cfg.storage.daemon_log))
    # detached: own session
    assert os.getsid(info["pid"]) == info["pid"]
    # idempotent
    assert daemon_mod.ensure_running(cfg, 5.0) is True
    assert _status(cfg)["pid"] == info["pid"]
    assert daemon_mod.stop(cfg, 15.0) is True
    assert not daemon_mod.socket_connectable(sock)
    deadline = time.monotonic() + 10
    while not _is_zombie(info["pid"]) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _is_zombie(info["pid"])  # the process really exited
    assert daemon_mod.stop(cfg, 1.0) is True  # stop when nothing runs


def _is_zombie(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def test_concurrent_starters_produce_a_single_daemon(real_config):
    cfg = real_config
    results, pids = [], []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def starter():
        barrier.wait(10)
        ok = daemon_mod.ensure_running(cfg, 25.0)
        pid = _status(cfg)["pid"] if ok else None
        with lock:
            results.append(ok)
            pids.append(pid)

    threads = [threading.Thread(target=starter) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(40)
    assert results == [True] * 8
    assert len(set(pids)) == 1


def test_subprocess_daemon_serves_jobs_and_state_survives_restart(real_config):
    cfg = real_config
    sock = str(cfg.path(cfg.storage.socket))
    assert daemon_mod.ensure_running(cfg, 20.0)
    _wait_ready(cfg)
    res = _submit(cfg, name="a")
    assert res["started"] is True and res["state"] == "STARTING"
    jid = res["job_id"]
    shown = rpc(sock, "show", {"job_id": jid})
    assert shown["env"] == {"API_KEY": "***"}
    assert rpc(sock, "cancel", {"job_id": jid})["cancelled"] == [jid]
    assert rpc(sock, "show", {"job_id": jid})["state"] == "CANCELLED"
    running = _submit(cfg, name="b")["job_id"]
    first_pid = _status(cfg)["pid"]
    assert daemon_mod.stop(cfg, 15.0) is True
    # restart: the DB survived; the fake executor of the new process has never seen job b,
    # so recovery finds it `gone` (definite evidence) and releases its reservation.
    assert daemon_mod.ensure_running(cfg, 20.0)
    assert _status(cfg)["pid"] != first_pid
    _wait_ready(cfg)
    after = rpc(sock, "show", {"job_id": running})
    assert after["state"] == "FAILED" and "disappeared" in after["failure_reason"]
    assert rpc(sock, "show", {"job_id": jid})["state"] == "CANCELLED"
    assert _submit(cfg, name="c")["job_id"] == running + 1  # ids keep counting


def test_second_foreground_daemon_is_refused_by_flock(real_config):
    cfg = real_config
    assert daemon_mod.ensure_running(cfg, 20.0)
    from gpuq.core.components import Components

    d = daemon_mod.Daemon(cfg, Components(engine=None, backends={}, executors={}))  # type: ignore[arg-type]
    assert d.run() == 2
    assert _status(cfg)["pid"] > 0


def test_startup_failure_is_reported_not_hung(real_config, monkeypatch):
    cfg = real_config
    monkeypatch.setenv("GPUQ_WIRING", "no_such_module_xyz:build")
    t0 = time.monotonic()
    assert (
        daemon_mod.ensure_running(cfg, 20.0) is False
    )  # child exits; do not wait the full timeout
    assert time.monotonic() - t0 < 15
    log = Path(cfg.path(cfg.storage.daemon_log)).read_text()
    assert "no_such_module_xyz" in log or "startup failed" in log or "Traceback" in log


def test_load_components_error_is_gpuq_error(real_config, monkeypatch):
    monkeypatch.setenv("GPUQ_WIRING", "no_such_module_xyz:build")
    with pytest.raises(ModuleNotFoundError):
        daemon_mod.load_components(real_config)
    monkeypatch.delenv("GPUQ_WIRING")
    try:
        daemon_mod.load_components(real_config)
    except GpuqError as e:  # gpuq.wiring is added later by the coordinator
        assert "gpuq.wiring" in e.message


# --------------------------------------------------------------------- systemd user service

from gpuq import userunit  # noqa: E402


def test_unit_argv_builds_transient_user_service(real_config, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hunter2")  # never handed to the daemon service
    argv = daemon_mod.unit_argv(real_config)
    assert argv[:4] == ["systemd-run", "--user", "--quiet", "--collect"]
    assert "--scope" not in argv  # a service is forked by systemd, outside the caller's tree
    unit = next(a for a in argv if a.startswith("--unit="))
    assert unit.startswith("--unit=gpuq-daemon-")
    for prop in ("KillMode=process", "OOMPolicy=continue", "TasksMax=infinity"):
        assert f"--property={prop}" in argv
    setenv = {a.split("=", 1)[1].split("=", 1)[0] for a in argv if a.startswith("--setenv=")}
    assert {"PATH", "GPUQ_CONFIG", "GPUQ_WIRING", "PYTHONPATH", "GPUQ_LOCK_WAIT_S"} <= setenv
    assert "HF_TOKEN" not in setenv and "GPUQ_LOCK_FD" not in setenv
    assert argv[argv.index("--") + 1 :] == [sys.executable, "-m", "gpuq.daemon"]


def test_systemd_disabled_by_env():
    ok, reason = userunit.support({"GPUQ_SYSTEMD": "0"})
    assert not ok and "GPUQ_SYSTEMD" in reason


def test_failed_unit_start_falls_back_to_plain_spawn(real_config, monkeypatch):
    """systemd-run failing -> plain detached daemon that inherits the flock."""
    cfg = real_config
    monkeypatch.setattr(userunit, "support", lambda env=None: (True, "ok"))
    monkeypatch.setattr(
        daemon_mod, "unit_argv", lambda config: [sys.executable, "-c", "raise SystemExit(1)"]
    )
    assert daemon_mod.ensure_running(cfg, 20.0) is True
    info = _status(cfg)
    assert os.getsid(info["pid"]) == info["pid"]


def test_daemon_waits_for_the_starters_flock(real_config, monkeypatch):
    """Started as a service, the daemon takes the flock itself once the starter lets go."""
    cfg = real_config
    fd = daemon_mod.open_lock_file(cfg)
    assert daemon_mod.try_lock(fd)
    monkeypatch.setenv("GPUQ_LOCK_WAIT_S", "15")
    monkeypatch.delenv("GPUQ_LOCK_FD", raising=False)
    log = open(cfg.path(cfg.storage.daemon_log), "ab")
    proc = subprocess.Popen(
        [sys.executable, "-m", "gpuq.daemon"], stdout=log, stderr=log, start_new_session=True
    )
    try:
        time.sleep(0.5)
        assert proc.poll() is None  # still waiting for the lock, not exited
        os.close(fd)
        fd = -1
        deadline = time.monotonic() + 15
        while not daemon_mod.socket_connectable(str(cfg.path(cfg.storage.socket))):
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(0.05)
    finally:
        if fd >= 0:
            os.close(fd)
        daemon_mod.stop(cfg, 15.0)
        proc.wait(15)
        log.close()


@pytest.mark.skipif(not userunit.support({})[0], reason="no systemd user manager on this machine")
def test_daemon_runs_as_systemd_service_outside_the_callers_tree(real_config, monkeypatch):
    """Real systemd-run: the daemon is gpuq-daemon-*.service, forked by the user manager (not a
    descendant of this test), single instance, and stops cleanly."""
    cfg = real_config
    monkeypatch.setenv("GPUQ_SYSTEMD", "1")
    assert daemon_mod.ensure_running(cfg, 20.0) is True
    pid = _status(cfg)["pid"]
    unit = userunit.current_unit(pid)
    assert unit and unit.startswith("gpuq-daemon-") and unit.endswith(".service")
    ancestors, p = set(), pid
    while p > 1:
        p = int(Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()[1])
        ancestors.add(p)
    assert os.getpid() not in ancestors  # outside the caller's process tree
    assert daemon_mod.ensure_running(cfg, 5.0) is True
    assert _status(cfg)["pid"] == pid
    assert daemon_mod.stop(cfg, 15.0) is True
