"""End-to-end (coordinator-owned): real CLI -> real daemon subprocess -> real CpSatEngine,
real LocalExecutor + shim. Only the GPU backend is fake (no GPU is touched)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

TESTS = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "h"
    home.mkdir()
    sock = f"/tmp/gpuq-e2e-{os.getpid()}-{abs(hash(str(tmp_path))) % 10**6}.sock"
    cfg = {
        "storage": {
            "database": str(home / "jobs.db"),
            "jobs_dir": str(home / "jobs"),
            "socket": sock,
            "lock_file": str(home / "daemon.lock"),
            "daemon_log": str(home / "daemon.log"),
        },
        "hosts": {
            "local": {
                "type": "local",
                "safety_buffer_mib": 2048,
                "gpus": [
                    {"physical_index": 1, "model": "B200", "uuid": "GPU-fake-local-1"},
                    {"physical_index": 2, "model": "B200", "uuid": "GPU-fake-local-2"},
                ],
            }
        },
        "scheduler": {"poll_interval_seconds": 0.3, "stagger": {"max_wait_seconds": 0}},
    }
    (home / "config.yaml").write_text(yaml.safe_dump(cfg))
    e = dict(os.environ)
    e.update(
        GPUQ_CONFIG=str(home / "config.yaml"),
        GPUQ_WIRING="e2e_wiring:build_components",
        PYTHONPATH=os.pathsep.join([str(TESTS), str(HERE), os.environ.get("PYTHONPATH", "")]),
    )
    e.pop("GPUQ_OUTPUT", None)
    yield {"env": e, "home": home, "cwd": tmp_path}
    _gpuq(e, tmp_path, "daemon", "stop", check=False)


def _gpuq(env, cwd, *args, check=True, timeout=120):
    p = subprocess.run(
        [sys.executable, "-c", "from gpuq.cli import main; main()", *args],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
    )
    if check and p.returncode not in (0, 1, 2):
        raise AssertionError(f"gpuq {args} -> {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def _json(p):
    return json.loads(p.stdout)


def submit(e, *cmd, extra=()):
    p = _gpuq(e["env"], e["cwd"], "submit", "--json", "--project", "e2e", *extra, "--", *cmd)
    assert p.returncode == 0, p.stdout + p.stderr
    return _json(p)["job_id"]


def py(code):
    return [sys.executable, "-c", code]


def test_submit_wait_logs_show(env):
    jid = submit(env, *py("print('hello from job')"), extra=("--vram", "1G"))
    w = _gpuq(env["env"], env["cwd"], "wait", str(jid), "--timeout", "60s")
    assert w.returncode == 0, w.stdout + w.stderr
    assert "COMPLETED" in w.stdout
    logs = _gpuq(env["env"], env["cwd"], "logs", str(jid))
    assert "hello from job" in logs.stdout
    show = _json(_gpuq(env["env"], env["cwd"], "show", str(jid), "--json"))
    assert show["state"] == "COMPLETED" and show["exit_code"] == 0
    assert show["assigned_gpus"] and show["assigned_gpus"][0].startswith("local:")


def test_failure_and_dependency(env):
    bad = submit(
        env,
        *py("import sys; sys.stderr.write('boom\\n'); sys.exit(3)"),
        extra=("--vram", "1G", "--no-retry"),
    )
    dep = submit(env, *py("print('never')"), extra=("--vram", "1G", "--after-ok", str(bad)))
    w = _gpuq(env["env"], env["cwd"], "wait", str(bad), str(dep), "--timeout", "60s")
    assert w.returncode == 1
    sb = _json(_gpuq(env["env"], env["cwd"], "show", str(bad), "--json"))
    assert sb["state"] == "FAILED" and sb["exit_code"] == 3
    assert any("boom" in ln for ln in sb.get("stderr_tail", []))
    sd = _json(_gpuq(env["env"], env["cwd"], "show", str(dep), "--json"))
    assert sd["state"] == "DEPENDENCY_FAILED"


def test_dependency_success_chain(env):
    a = submit(env, *py("import time; time.sleep(1); print('a')"), extra=("--vram", "1G"))
    b = submit(env, *py("print('b')"), extra=("--vram", "1G", "--after-ok", str(a)))
    w = _gpuq(env["env"], env["cwd"], "wait", str(b), "--timeout", "60s")
    assert w.returncode == 0, w.stdout + w.stderr


def test_oom_auto_retry_keeps_attempt_logs(env):
    marker = env["cwd"] / "attempted"
    code = (
        "import os,sys\n"
        f"m={str(marker)!r}\n"
        "if not os.path.exists(m):\n"
        "    open(m,'w').close()\n"
        "    sys.stderr.write('torch.OutOfMemoryError: CUDA out of memory\\n')\n"
        "    sys.exit(1)\n"
        "print('second attempt ok')\n"
    )
    jid = submit(env, *py(code), extra=("--vram", "1G"))
    w = _gpuq(env["env"], env["cwd"], "wait", str(jid), "--timeout", "90s")
    assert w.returncode == 0, w.stdout + w.stderr
    s = _json(_gpuq(env["env"], env["cwd"], "show", str(jid), "--json"))
    assert s["state"] == "COMPLETED" and s["retry_count"] == 1
    assert s["reserved_mib_per_gpu"] > 1127  # 1G * 1.1 bumped by 1.25
    attempts = list((env["home"] / "jobs" / "failed").glob(f"{jid}.a*"))
    assert len(attempts) == 1
    assert "CUDA out of memory" in (attempts[0] / "stderr").read_text()


def test_cancel_running(env):
    jid = submit(env, *py("import time; time.sleep(120)"), extra=("--vram", "1G"))
    for _ in range(100):
        if _json(_gpuq(env["env"], env["cwd"], "show", str(jid), "--json"))["state"] in (
            "STARTING",
            "RUNNING",
        ):
            break
        time.sleep(0.2)
    meta = json.loads((env["home"] / "jobs" / str(jid) / "meta.json").read_text())
    c = _gpuq(env["env"], env["cwd"], "cancel", str(jid))
    assert c.returncode == 0, c.stdout + c.stderr
    w = _gpuq(env["env"], env["cwd"], "wait", str(jid), "--timeout", "60s")
    assert "CANCELLED" in w.stdout
    assert not Path(f"/proc/{meta['pid']}").exists()


def test_daemon_restart_keeps_job(env):
    jid = submit(env, *py("import time; time.sleep(4); print('survived')"), extra=("--vram", "1G"))
    for _ in range(100):
        if (env["home"] / "jobs" / str(jid) / "meta.json").exists():
            break
        time.sleep(0.1)
    meta = json.loads((env["home"] / "jobs" / str(jid) / "meta.json").read_text())
    s = _gpuq(env["env"], env["cwd"], "daemon", "stop")
    assert s.returncode == 0, s.stdout + s.stderr
    assert Path(f"/proc/{meta['pid']}").exists(), "job died with the daemon"
    w = _gpuq(env["env"], env["cwd"], "wait", str(jid), "--timeout", "60s")  # auto-starts
    assert w.returncode == 0, w.stdout + w.stderr
    assert "survived" in _gpuq(env["env"], env["cwd"], "logs", str(jid)).stdout
    assert len(list((env["home"] / "jobs").glob(f"{jid}*"))) == 1  # no duplicate run


def test_pending_explain_and_backfill(env, monkeypatch):
    env["env"]["GPUQ_E2E_USED_MIB"] = "150000,170000"  # ~29G and ~11G effective free
    big = submit(env, *py("print(1)"), extra=("--vram", "40G"))
    small = submit(env, *py("print(2)"), extra=("--vram", "5G"))
    w = _gpuq(env["env"], env["cwd"], "wait", str(small), "--timeout", "60s")
    assert w.returncode == 0, w.stdout + w.stderr
    ex = _gpuq(env["env"], env["cwd"], "explain", str(big))
    assert "PENDING" in ex.stdout and "local:1" in ex.stdout, ex.stdout
    _gpuq(env["env"], env["cwd"], "cancel", str(big))
