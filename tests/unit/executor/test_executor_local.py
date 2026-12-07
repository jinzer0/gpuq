"""LocalExecutor with real (non-GPU) processes: launch, status, idempotency, cleanup."""

from __future__ import annotations

import json
import os
import signal
import stat
import sys
from pathlib import Path

import pytest
from exec_helpers import GPUS, mk_job, pid_alive, py, wait_exited, wait_until

from gpuq.contracts import jobdir
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.protocols import Executor
from gpuq.executor.local import LocalExecutor


def test_satisfies_executor_protocol(executor):
    assert isinstance(executor, Executor)
    assert executor.host == "local"


def test_exit_code_zero_and_nonzero_recorded(executor, tmp_path):
    executor.launch(mk_job(1, py("print('hi')")), GPUS, {})
    st = wait_exited(executor, 1)
    assert (st.state, st.exit_code, st.signal) == ("exited", 0, None)
    assert executor.read_logs(1).lines == ("hi",)

    executor.launch(mk_job(2, ["sh", "-c", "echo oops >&2; exit 7"]), GPUS, {})
    st = wait_exited(executor, 2)
    assert (st.state, st.exit_code, st.signal) == ("exited", 7, None)
    assert executor.read_logs(2, stream="stderr").lines == ("oops",)
    assert executor.read_logs(2, stream="stdout").lines == ()


def test_signal_killed_job_recorded(executor):
    res = executor.launch(mk_job(3, ["sh", "-c", "kill -KILL $$"]), GPUS, {})
    assert res.pid > 0
    st = wait_exited(executor, 3)
    assert st.state == "exited" and st.exit_code is None and st.signal == signal.SIGKILL


def test_launch_result_and_job_dir_layout(executor, tmp_path):
    res = executor.launch(mk_job(4, ["sleep", "30"]), GPUS, {"SECRET_TOKEN": "abc"})
    jd = tmp_path / "jobs" / "4"
    assert stat.S_IMODE(jd.stat().st_mode) == 0o700
    assert stat.S_IMODE((jd / "spec.json").stat().st_mode) == 0o600
    meta = jobdir.read_meta(str(jd))
    assert meta is not None
    assert (res.pid, res.start_time, res.boot_id) == (meta.pid, meta.pid_start_time, meta.boot_id)
    assert res.boot_id == jobdir.boot_id()
    assert meta.gpu_indices == [1]
    assert meta.shim_pid != meta.pid and meta.pid == jobdir.proc_session_id(meta.pid)
    assert jobdir.proc_alive(res.pid, res.start_time)
    assert executor.status(4).state == "running"
    # the shim is not in the job's session, so killpg(job) can never kill it
    assert jobdir.proc_session_id(meta.shim_pid) != meta.pid
    spec = json.loads((jd / "spec.json").read_text())
    assert spec["env"]["SECRET_TOKEN"] == "abc"
    assert spec["env"]["CUDA_VISIBLE_DEVICES"] == "1"


def test_idempotent_launch_single_process(executor):
    job = mk_job(5, ["sleep", "30"])
    first = executor.launch(job, GPUS, {})
    second = executor.launch(job, GPUS, {})
    assert second == first
    assert len(_pids_with_tag(5)) == 1


def _pids_with_tag(job_id: int) -> list[int]:
    from gpuq.executor.process import find_job_processes

    return find_job_processes(job_id, 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"command": ["definitely-not-a-command-xyz"]},
        {"command": ["sleep", "1"], "cwd": "/nonexistent/dir/xyz"},
    ],
)
def test_launch_failure_raises_and_writes_exit_error(executor, tmp_path, kwargs):
    job = mk_job(6, kwargs["command"], cwd=kwargs.get("cwd"))
    with pytest.raises(GpuqError) as ei:
        executor.launch(job, GPUS, {})
    assert ei.value.code == ErrorCode.LAUNCH_FAILED
    assert ei.value.hint
    rec = jobdir.read_exit(str(tmp_path / "jobs" / "6"))
    assert rec is not None and rec.error and rec.exit_code is None
    st = executor.status(6)
    assert st.state == "exited" and st.exit_code is None and st.reason == rec.error
    assert not (tmp_path / "jobs" / "6" / "meta.json").exists()


def test_launch_can_be_retried_after_failure(executor):
    with pytest.raises(GpuqError):
        executor.launch(mk_job(7, ["nope-xyz-cmd"]), GPUS, {})
    executor.launch(mk_job(7, py("pass")), GPUS, {})
    assert wait_exited(executor, 7).exit_code == 0


def test_status_never_launched_is_gone(executor):
    st = executor.status(999)
    assert st.state == "gone" and "never launched" in st.reason


def test_boot_id_mismatch_is_gone(executor, tmp_path):
    executor.launch(mk_job(8, ["sleep", "30"]), GPUS, {})
    mp = tmp_path / "jobs" / "8" / "meta.json"
    meta = json.loads(mp.read_text())
    real_boot = meta["boot_id"]
    meta["boot_id"] = "00000000-0000-0000-0000-000000000000"
    mp.write_text(json.dumps(meta))
    st = executor.status(8)
    assert st.state == "gone" and "reboot" in st.reason
    # cancel must not signal anything after a (claimed) reboot
    assert executor.cancel(8, grace_s=0.1) is True
    assert pid_alive(meta["pid"])
    meta["boot_id"] = real_boot
    mp.write_text(json.dumps(meta))  # restore so teardown can cancel


def test_unknown_format_version_is_unknown(executor, tmp_path):
    executor.launch(mk_job(9, ["sleep", "30"]), GPUS, {})
    mp = tmp_path / "jobs" / "9" / "meta.json"
    meta = json.loads(mp.read_text())
    meta["format_version"] = jobdir.FORMAT_VERSION + 1
    mp.write_text(json.dumps(meta))
    assert executor.status(9).state == "unknown"
    assert executor.cancel(9, grace_s=0.1) is True  # refuses to signal blindly
    assert pid_alive(meta["pid"])
    meta["format_version"] = jobdir.FORMAT_VERSION
    mp.write_text(json.dumps(meta))  # restore so teardown can cancel


def test_unknown_format_version_in_exit_json(executor, tmp_path):
    executor.launch(mk_job(10, py("pass")), GPUS, {})
    wait_exited(executor, 10)
    ep = tmp_path / "jobs" / "10" / "exit.json"
    rec = json.loads(ep.read_text())
    rec["format_version"] = 99
    ep.write_text(json.dumps(rec))
    assert executor.status(10).state == "unknown"


def test_corrupt_meta_is_unknown(executor, tmp_path):
    jd = tmp_path / "jobs" / "11"
    jd.mkdir(parents=True)
    (jd / "meta.json").write_text("{not json")
    assert executor.status(11).state == "unknown"


def test_dir_without_meta_is_unknown(executor, tmp_path):
    (tmp_path / "jobs" / "12").mkdir(parents=True)
    assert executor.status(12).state == "unknown"


def test_shim_death_without_exit_json_is_gone(executor, tmp_path):
    executor.launch(mk_job(13, ["sleep", "30"]), GPUS, {})
    meta = jobdir.read_meta(str(tmp_path / "jobs" / "13"))
    # we started this shim and job ourselves: kill both, simulating a lost exit code
    os.kill(meta.shim_pid, signal.SIGKILL)
    os.killpg(meta.pid, signal.SIGKILL)
    wait_until(lambda: not pid_alive(meta.shim_pid) and not pid_alive(meta.pid))
    st = executor.status(13)
    assert st.state == "gone" and "exit code lost" in st.reason and st.exit_code is None


def test_job_alive_after_shim_death_is_running(executor, tmp_path):
    executor.launch(mk_job(14, ["sleep", "30"]), GPUS, {})
    meta = jobdir.read_meta(str(tmp_path / "jobs" / "14"))
    os.kill(meta.shim_pid, signal.SIGKILL)
    wait_until(lambda: not pid_alive(meta.shim_pid))
    assert executor.status(14).state == "running"
    assert executor.cancel(14, grace_s=2.0) is True
    assert not pid_alive(meta.pid)


def test_cleanup_refuses_running_then_removes_finished(executor, tmp_path):
    executor.launch(mk_job(15, ["sleep", "30"]), GPUS, {})
    with pytest.raises(GpuqError) as ei:
        executor.cleanup(15)
    assert ei.value.code == ErrorCode.INVALID_STATE
    assert (tmp_path / "jobs" / "15").exists()
    assert executor.cancel(15, grace_s=2.0) is True
    st = wait_exited(executor, 15)
    assert st.state == "exited" and st.signal == signal.SIGTERM
    executor.cleanup(15)
    assert not (tmp_path / "jobs" / "15").exists()
    executor.cleanup(15)  # idempotent
    assert executor.status(15).state == "gone"


def test_read_logs_unknown_job(executor):
    with pytest.raises(GpuqError) as ei:
        executor.read_logs(404)
    assert ei.value.code == ErrorCode.JOB_NOT_FOUND


def test_custom_python_and_host(tmp_path):
    ex = LocalExecutor(tmp_path / "j", host="box", python=sys.executable)
    assert ex.host == "box"
    try:
        ex.launch(mk_job(1, py("pass")), GPUS, {})
        assert wait_exited(ex, 1).exit_code == 0
    finally:
        ex.cancel(1, grace_s=0.1)


def test_cwd_and_env_passed(executor, tmp_path):
    cwd = tmp_path / "work"
    cwd.mkdir()
    executor.launch(
        mk_job(16, py("import os;print(os.getcwd());print(os.environ['MYVAR'])"), cwd=str(cwd)),
        GPUS,
        {"MYVAR": "hello", "PATH": os.environ["PATH"]},
    )
    assert wait_exited(executor, 16).exit_code == 0
    assert executor.read_logs(16).lines == (str(cwd), "hello")


def test_nothing_written_outside_tmp(executor, tmp_path):
    executor.launch(mk_job(17, py("pass")), GPUS, {})
    wait_exited(executor, 17)
    assert Path(executor.jobs_dir).is_relative_to(tmp_path)
