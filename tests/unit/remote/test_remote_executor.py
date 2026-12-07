"""RemoteExecutor + agent: launch/status/cancel/cleanup, idempotency and transport failures."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import replace

import pytest
from fakes import make_job
from remote_support import (
    AGENT,
    FailingTransport,
    FlakyTransport,
    LocalTransport,
    is_live,
    wait_until,
)

from gpuq.contracts import jobdir
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import ExecStatus, GpuRef, LaunchResult
from gpuq.contracts.protocols import Executor
from gpuq.executor.remote import RemoteExecutor

GPU = [GpuRef("rtx5090", 0)]
SLEEP = (sys.executable, "-c", "import time; time.sleep(120)")


def job(job_id: int, command=SLEEP, env=None):
    j = make_job(job_id, command=command, host="rtx5090")
    return replace(j, spec=replace(j.spec, cwd=os.getcwd(), env=env or {}))


def test_is_executor_protocol(executor):
    assert isinstance(executor, Executor)
    assert executor.host == "rtx5090"


def test_launch_running_then_exited_with_code(executor):
    j = job(1, (sys.executable, "-c", "import sys,time; time.sleep(1.0); sys.exit(3)"))
    res = executor.launch(j, GPU, {"FOO": "bar"})
    assert isinstance(res, LaunchResult)
    assert res.boot_id == jobdir.boot_id()
    assert res.start_time == jobdir.proc_start_time(res.pid)
    assert executor.status(1) == ExecStatus("running", reason=None)
    st = wait_until(lambda: (s := executor.status(1)).state == "exited" and s)
    assert st.exit_code == 3 and st.signal is None


def test_launch_passes_env_and_gpu_indices_to_job(executor, jobs_dir):
    code = "import os; e = os.environ; print(e['FOO'], e['CUDA_VISIBLE_DEVICES'], e['GPUQ_JOB_ID'])"
    executor.launch(job(2, (sys.executable, "-c", code)), [GpuRef("rtx5090", 0)], {"FOO": "bar"})
    wait_until(lambda: executor.status(2).state == "exited")
    assert (jobs_dir / "2" / "stdout").read_text().strip() == "bar 0 2"
    assert oct((jobs_dir / "2").stat().st_mode & 0o777) == "0o700"
    assert oct((jobs_dir / "2" / "spec.json").stat().st_mode & 0o777) == "0o600"


def test_duplicate_launch_returns_same_meta_and_starts_nothing(executor, jobs_dir, tmp_path):
    marker = tmp_path / "marker"
    code = f"open({str(marker)!r}, 'a').write('x\\n'); import time; time.sleep(120)"
    j = job(3, (sys.executable, "-c", code))
    first = executor.launch(j, GPU, {})
    wait_until(marker.exists)
    again = executor.launch(j, GPU, {})
    assert again == first
    time.sleep(0.3)
    assert marker.read_text() == "x\n"  # the command ran once only
    rc_data = executor.client.call(
        "launch",
        "--job-id",
        "3",
        stdin=json.dumps(
            {"job_id": 3, "command": list(SLEEP), "cwd": ".", "env": {}, "gpu_indices": [0]}
        ).encode(),
    )
    assert rc_data["duplicate"] is True


def test_concurrent_duplicate_launches_start_exactly_one_job(jobs_dir, tmp_path):
    marker = tmp_path / "marker"
    code = f"open({str(marker)!r}, 'a').write('x\\n'); import time; time.sleep(120)"
    j = job(4, (sys.executable, "-c", code))
    results: list = []
    errors: list = []
    barrier = threading.Barrier(2)

    def go():
        ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=LocalTransport(jobs_dir))
        barrier.wait()
        try:
            results.append(ex.launch(j, GPU, {}))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=go) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors
    assert len(results) == 2 and results[0] == results[1]
    wait_until(marker.exists)
    time.sleep(0.3)
    assert marker.read_text() == "x\n"


def test_launch_failure_raises_launch_failed(executor):
    j = job(5, ("/nonexistent/binary",))
    with pytest.raises(GpuqError) as ei:
        executor.launch(j, GPU, {})
    assert ei.value.code == ErrorCode.LAUNCH_FAILED
    # the failure is recorded: status says exited-with-reason, not running
    st = executor.status(5)
    assert st.state == "exited" and st.reason and st.exit_code is None
    # a retried launch reports the same failure instead of starting anything
    with pytest.raises(GpuqError) as ei2:
        executor.launch(j, GPU, {})
    assert ei2.value.code == ErrorCode.LAUNCH_FAILED


def test_launch_in_flight_dir_is_not_relaunched(executor, jobs_dir, transport):
    (jobs_dir / "6").mkdir(parents=True)
    (jobs_dir / "6" / "spec.json").write_text("{}")  # launcher claimed it, no meta yet
    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=transport)
    rc, out, _ = transport.run(
        ["python3", str(AGENT), "launch", "--job-id", "6", "--meta-wait", "0.3"],
        json.dumps({"job_id": 6, "command": ["true"], "cwd": ".", "env": {}}).encode(),
        30,
    )
    assert rc != 0 and json.loads(out)["error"]["code"] == "LAUNCH_IN_FLIGHT"
    assert ex.status(6).state == "unknown"  # keeps the reservation


def test_stale_empty_dir_is_taken_over(jobs_dir, transport):
    d = jobs_dir / "7"
    d.mkdir(parents=True)  # launcher crashed right after mkdir: no spec.json
    old = time.time() - 3600
    os.utime(d, (old, old))
    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=transport)
    res = ex.launch(job(7), GPU, {})
    assert is_live(res.pid)


# ------------------------------------------------------------------ status


def test_status_gone_when_never_launched(executor):
    st = executor.status(999)
    assert st.state == "gone" and "never launched" in st.reason


def test_status_gone_after_reboot(executor, jobs_dir):
    executor.launch(job(8), GPU, {})
    mp = jobs_dir / "8" / "meta.json"
    meta = json.loads(mp.read_text())
    meta["boot_id"] = "00000000-0000-0000-0000-000000000000"
    mp.write_text(json.dumps(meta))
    st = executor.status(8)
    assert st.state == "gone" and "reboot" in st.reason


def test_status_exit_code_lost(executor, jobs_dir):
    executor.launch(job(9), GPU, {})
    meta = jobdir.read_meta(str(jobs_dir / "9"))
    # kill shim and job hard: nobody is left to write exit.json
    import signal

    os.kill(meta.shim_pid, signal.SIGKILL)
    os.killpg(meta.pid, signal.SIGKILL)
    wait_until(lambda: not is_live(meta.pid) and not is_live(meta.shim_pid))
    st = executor.status(9)
    assert st.state == "gone" and "exit code lost" in st.reason


def test_status_unknown_for_newer_format(executor, jobs_dir):
    executor.launch(job(10), GPU, {})
    mp = jobs_dir / "10" / "meta.json"
    meta = json.loads(mp.read_text())
    meta["format_version"] = 99
    mp.write_text(json.dumps(meta))
    assert executor.status(10).state == "unknown"


def test_status_pid_reuse_is_not_running(executor, jobs_dir):
    """A live pid with a different start time is not our job (and shim is dead too)."""
    executor.launch(job(11, (sys.executable, "-c", "pass")), GPU, {})
    wait_until(lambda: executor.status(11).state == "exited")
    (jobs_dir / "11" / "exit.json").unlink()
    mp = jobs_dir / "11" / "meta.json"
    meta = json.loads(mp.read_text())
    meta["pid"], meta["pid_start_time"] = os.getpid(), 1  # alive pid, wrong start time
    meta["shim_pid"], meta["shim_start_time"] = os.getpid(), 1
    mp.write_text(json.dumps(meta))
    assert executor.status(11).state == "gone"


# ------------------------------------------------------------------ cancel


def test_cancel_kills_job_but_not_unrelated_processes(executor, spawn, jobs_dir):
    bystander = spawn(list(SLEEP))
    other = executor.launch(job(21), GPU, {})  # another gpuq job must survive too
    res = executor.launch(job(20), GPU, {})
    assert is_live(res.pid)
    assert executor.cancel(20, grace_s=5.0) is True
    assert not is_live(res.pid)
    assert is_live(bystander.pid)
    assert is_live(other.pid)
    st = wait_until(lambda: (s := executor.status(20)).state == "exited" and s)
    assert st.signal is not None  # killed by a signal
    assert executor.cancel(20, grace_s=1.0) is True  # idempotent


def test_cancel_kills_children_and_tagged_escapees(executor, jobs_dir, tmp_path):
    pidfile = tmp_path / "pids"
    code = (
        "import subprocess, sys, time\n"
        "c1 = subprocess.Popen(['sleep', '120'])\n"  # same session
        "c2 = subprocess.Popen(['sleep', '120'], start_new_session=True)\n"  # escaped, tagged
        f"open({str(pidfile)!r}, 'w').write(f'{{c1.pid}} {{c2.pid}}')\n"
        "time.sleep(120)\n"
    )
    res = executor.launch(job(22, (sys.executable, "-c", code)), GPU, {})
    c1, c2 = (int(x) for x in wait_until(lambda: pidfile.exists() and pidfile.read_text()).split())
    assert is_live(c1) and is_live(c2)
    assert executor.cancel(22, grace_s=3.0) is True
    wait_until(lambda: not is_live(c1) and not is_live(c2) and not is_live(res.pid))


def test_cancel_escalates_to_sigkill_after_grace(executor):
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)"
    res = executor.launch(job(23, (sys.executable, "-c", code)), GPU, {})
    time.sleep(0.5)  # let the handler install
    t0 = time.monotonic()
    assert executor.cancel(23, grace_s=1.0) is True
    assert time.monotonic() - t0 >= 1.0
    assert not is_live(res.pid)


def test_cancel_unknown_job_is_noop(executor):
    assert executor.cancel(12345, grace_s=0.1) is True


def test_cancel_does_not_touch_reused_pid(executor, jobs_dir, spawn):
    """meta.json for a finished job whose pid now belongs to someone else: nothing is killed."""
    executor.launch(job(24, (sys.executable, "-c", "pass")), GPU, {})
    wait_until(lambda: executor.status(24).state == "exited")
    victim = spawn(list(SLEEP), start_new_session=True)  # sid == pid, different start time
    mp = jobs_dir / "24" / "meta.json"
    meta = json.loads(mp.read_text())
    meta["pid"] = victim.pid
    meta["pid_start_time"] = (jobdir.proc_start_time(victim.pid) or 0) + 1000
    mp.write_text(json.dumps(meta))
    assert executor.cancel(24, grace_s=0.2) is True
    assert is_live(victim.pid)


# ------------------------------------------------------------------ cleanup


def test_cleanup_removes_finished_job_dir(executor, jobs_dir):
    executor.launch(job(30, (sys.executable, "-c", "pass")), GPU, {})
    wait_until(lambda: executor.status(30).state == "exited")
    executor.cleanup(30)
    assert not (jobs_dir / "30").exists()
    executor.cleanup(30)  # idempotent


def test_cleanup_refuses_running_job(executor, jobs_dir):
    executor.launch(job(31), GPU, {})
    with pytest.raises(GpuqError) as ei:
        executor.cleanup(31)
    assert ei.value.code == ErrorCode.INVALID_STATE
    assert (jobs_dir / "31").exists()


def test_cleanup_older_than_days(executor, jobs_dir):
    for jid in (40, 41):
        executor.launch(job(jid, (sys.executable, "-c", "pass")), GPU, {})
    executor.launch(job(42), GPU, {})  # still running
    for jid in (40, 41):
        wait_until(lambda jid=jid: executor.status(jid).state == "exited")
    # age job 40 by 31 days
    ep = jobs_dir / "40" / "exit.json"
    rec = json.loads(ep.read_text())
    rec["finished_at"] = time.time() - 31 * 86400
    ep.write_text(json.dumps(rec))
    # running job's directory looks ancient too, but must never be removed
    old = time.time() - 90 * 86400
    os.utime(jobs_dir / "42", (old, old))
    removed = executor.cleanup_older_than(30)
    assert removed == [40]
    assert not (jobs_dir / "40").exists()
    assert (jobs_dir / "41").exists() and (jobs_dir / "42").exists()


# ------------------------------------------------------------------ transport failures


def test_status_transport_failure_is_unknown_never_gone():
    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=FailingTransport("timed out"))
    st = ex.status(1)
    assert st.state == "unknown" and "unreachable" in st.reason


def test_status_garbage_response_is_unknown(jobs_dir):
    class Garbage:
        def run(self, argv, stdin, timeout_s):
            return 0, b"Welcome to host!\n", b""

    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=Garbage())
    assert ex.status(1).state == "unknown"


def test_status_python_missing_is_unknown():
    class NoPython:
        def run(self, argv, stdin, timeout_s):
            return 127, b"", b"python3: command not found"

    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=NoPython())
    st = ex.status(1)
    assert st.state == "unknown" and "not found" in st.reason


def test_launch_retries_once_after_transport_failure(jobs_dir):
    inner = LocalTransport(jobs_dir)
    flaky = FlakyTransport(inner, failures=1)
    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=flaky)
    res = ex.launch(job(50), GPU, {})
    assert len(flaky.calls) == 2 and is_live(res.pid)


def test_launch_retry_after_lost_response_does_not_duplicate(jobs_dir, tmp_path):
    """First attempt launched but the response was lost; the retry sees the existing job."""
    marker = tmp_path / "marker"
    code = f"open({str(marker)!r}, 'a').write('x\\n'); import time; time.sleep(120)"
    inner = LocalTransport(jobs_dir)

    class LosesFirstResponse:
        n = 0

        def run(self, argv, stdin, timeout_s):
            out = inner.run(argv, stdin, timeout_s)
            self.n += 1
            if self.n == 1:
                from gpuq.executor.remote import TransportError

                raise TransportError("connection dropped after command was sent")
            return out

    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=LosesFirstResponse())
    res = ex.launch(job(51, (sys.executable, "-c", code)), GPU, {})
    wait_until(marker.exists)
    time.sleep(0.3)
    assert marker.read_text() == "x\n"
    assert is_live(res.pid)


def test_launch_host_unreachable_after_retry():
    t = FailingTransport("Connection refused")
    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=t)
    with pytest.raises(GpuqError) as ei:
        ex.launch(job(52), GPU, {"SECRET": "hunter2"})
    assert ei.value.code == ErrorCode.HOST_UNREACHABLE
    assert len(t.calls) == 2
    assert "hunter2" not in str(ei.value) and "hunter2" not in (ei.value.hint or "")


def test_cancel_transport_failure_raises_unreachable():
    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=FailingTransport())
    with pytest.raises(GpuqError) as ei:
        ex.cancel(1)
    assert ei.value.code == ErrorCode.HOST_UNREACHABLE


def test_secrets_never_in_argv_only_in_stdin(jobs_dir):
    t = LocalTransport(jobs_dir)
    ex = RemoteExecutor("rtx5090", "rtx5090", str(AGENT), transport=t)
    secret = "s3cr3t-token-value"
    j = job(53, (sys.executable, "-c", "import os; print(len(os.environ['HF_TOKEN']))"))
    ex.launch(j, GPU, {"HF_TOKEN": secret, "WANDB_API_KEY": secret + "2"})
    wait_until(lambda: ex.status(53).state == "exited")
    ex.read_logs(53)
    ex.cancel(53, grace_s=0.1)
    launch_calls = [c for c in t.calls if "launch" in c[0]]
    assert launch_calls and secret.encode() in launch_calls[0][1]
    for argv, _stdin in t.calls:
        assert not any(secret in a for a in argv)
    assert (jobs_dir / "53" / "stdout").read_text().strip() == str(len(secret))


def test_agent_version(executor):
    v = executor.agent_version()
    assert v["format_version"] == 1 and v["jobdir_format_version"] == jobdir.FORMAT_VERSION
    assert v["shim_present"] is True
