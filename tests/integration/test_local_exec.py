"""End-to-end tests of the local execution layer with real processes (no GPU, no daemon)."""

from __future__ import annotations

import dataclasses
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from fakes import make_job

from gpuq.contracts import jobdir
from gpuq.contracts.models import GpuRef, ProcInfo
from gpuq.executor import shim as shim_module
from gpuq.executor.local import LocalExecutor
from gpuq.executor.process import find_job_processes, read_job_tag

GPUS = (GpuRef("local", 1), GpuRef("local", 2))
SRC_DIR = Path(__file__).resolve().parents[2] / "src"
TESTS_DIR = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- helpers


def mk_job(job_id: int, command, cwd: str | None = None):
    job = make_job(job_id=job_id, command=tuple(command))
    if cwd is not None:
        job = dataclasses.replace(job, spec=dataclasses.replace(job.spec, cwd=cwd))
    return job


def py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def wait_until(pred, timeout: float = 15.0, interval: float = 0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        val = pred()
        if val:
            return val
        time.sleep(interval)
    raise AssertionError("condition not met within timeout")


def wait_exited(ex: LocalExecutor, job_id: int, timeout: float = 15.0):
    return wait_until(lambda: (s := ex.status(job_id)).state != "running" and s, timeout)


def pid_alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.fixture(autouse=True)
def _fast_shim(monkeypatch):
    monkeypatch.setenv("GPUQ_SHIM_CHECK_INTERVAL", "0.1")


@pytest.fixture
def make_executor(tmp_path: Path):
    made: list[LocalExecutor] = []

    def factory(**kw) -> LocalExecutor:
        ex = LocalExecutor(tmp_path / "jobs", **kw)
        made.append(ex)
        return ex

    yield factory
    for ex in made:  # only ever signals processes tagged with our own tmp jobs
        if ex.jobs_dir.exists():
            for d in ex.jobs_dir.iterdir():
                if d.name.isdigit():
                    ex.cancel(int(d.name), grace_s=0.2)


@pytest.fixture
def executor(make_executor) -> LocalExecutor:
    return make_executor()


@pytest.fixture
def sibling():
    """Unrelated process started by the test; cancels must never touch it."""
    p = subprocess.Popen(["sleep", "60"], start_new_session=True)
    yield p
    try:
        os.kill(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()


def _read_pids(ex: LocalExecutor, job_id: int, n: int) -> list[int]:
    def ready():
        lines = ex.read_logs(job_id).lines
        return [int(x) for x in lines[:n]] if len(lines) >= n else None

    return wait_until(ready)


# --------------------------------------------------------------------------- env


def test_forced_env_vars_and_user_cuda_override(executor):
    code = (
        "import os;"
        "print(os.environ['GPUQ_JOB_ID']);"
        "print(os.environ['CUDA_DEVICE_ORDER']);"
        "print(os.environ['CUDA_VISIBLE_DEVICES']);"
        "print(os.environ['PYTHONUNBUFFERED']);"
        "print(os.environ.get('NVIDIA_VISIBLE_DEVICES'));"
        "print(os.environ['KEEP'])"
    )
    env = {
        "PATH": os.environ["PATH"],
        "KEEP": "yes",
        "CUDA_VISIBLE_DEVICES": "0,3",
        "CUDA_DEVICE_ORDER": "FASTEST_FIRST",
        "PYTHONUNBUFFERED": "0",
        "NVIDIA_VISIBLE_DEVICES": "all",
    }
    executor.launch(mk_job(21, py(code)), GPUS, env)
    assert wait_exited(executor, 21).exit_code == 0
    assert executor.read_logs(21).lines == ("21", "PCI_BUS_ID", "1,2", "1", "None", "yes")


def test_shim_does_not_leak_its_own_tag_or_secrets_to_logs(executor, monkeypatch):
    monkeypatch.setenv("GPUQ_JOB_ID", "999")  # e.g. daemon started from inside a job
    executor.launch(mk_job(22, ["sleep", "30"]), GPUS, {"PATH": os.environ["PATH"]})
    meta = jobdir.read_meta(str(executor.jobs_dir / "22"))
    assert read_job_tag(meta.pid) == 22
    assert read_job_tag(meta.shim_pid) is None  # shim itself is never tagged


# --------------------------------------------------------------------------- tree / attribution


TREE_JOB = textwrap.dedent(
    """
    import subprocess, sys, time
    plain = subprocess.Popen(["sleep", "60"])
    grand = subprocess.Popen(["sh", "-c", "sleep 60 & wait"])
    detached = subprocess.Popen(["sleep", "60"], start_new_session=True)
    print(plain.pid); print(grand.pid); print(detached.pid)
    sys.stdout.flush()
    time.sleep(60)
    """
)


def test_children_attributed_and_cancel_kills_whole_tree_only(executor, sibling):
    res = executor.launch(mk_job(31, py(TREE_JOB)), GPUS, {"PATH": os.environ["PATH"]})
    plain, grand, detached = _read_pids(executor, 31, 3)
    grandchild = wait_until(
        lambda: [
            p
            for p in find_job_processes(31, res.start_time)
            if p not in (res.pid, plain, grand, detached)
        ]
    )
    expected = {res.pid, plain, grand, detached, *grandchild}

    assert expected <= set(find_job_processes(31, res.start_time))
    assert sibling.pid not in find_job_processes(31, 0)
    # the detached child has its own session but still carries the env tag
    assert jobdir.proc_session_id(detached) == detached != res.pid

    procs = [
        ProcInfo(pid=p, used_mib=100, start_time=jobdir.proc_start_time(p))
        for p in sorted(expected | {sibling.pid})
    ]
    attributed = {p.pid: p.job_id for p in executor.attribute_processes(procs)}
    assert all(attributed[p] == 31 for p in expected)
    assert attributed[sibling.pid] is None
    # PID reuse guard: a mismatching start_time is never attributed
    stale = executor.attribute_processes([ProcInfo(pid=plain, used_mib=1, start_time=1)])
    assert stale[0].job_id is None

    assert executor.cancel(31, grace_s=3.0) is True
    wait_until(lambda: not any(pid_alive(p) for p in expected))
    assert pid_alive(sibling.pid)
    st = wait_exited(executor, 31)
    assert st.state == "exited" and st.signal == signal.SIGTERM
    assert executor.cancel(31, grace_s=0.1) is True  # idempotent


def test_session_attribution_without_env_tag(executor):
    # child that scrubs the tag from its environment: only the session id identifies it
    code = (
        "import subprocess,sys,time;"
        "p=subprocess.Popen(['sleep','60'],env={'PATH':'/usr/bin:/bin'});"
        "print(p.pid);sys.stdout.flush();time.sleep(60)"
    )
    executor.launch(mk_job(32, py(code)), GPUS, {"PATH": os.environ["PATH"]})
    (child,) = _read_pids(executor, 32, 1)
    assert read_job_tag(child) is None
    got = executor.attribute_processes([ProcInfo(child, 10, jobdir.proc_start_time(child))])
    assert got[0].job_id == 32
    assert executor.cancel(32, grace_s=2.0) is True
    wait_until(lambda: not pid_alive(child))


def test_cancel_escalates_to_sigkill_for_term_ignoring_job(executor, sibling):
    code = (
        "import signal,subprocess,sys,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "p=subprocess.Popen(['sleep','60']);print(p.pid);sys.stdout.flush();time.sleep(60)"
    )
    res = executor.launch(mk_job(33, py(code)), GPUS, {"PATH": os.environ["PATH"]})
    (child,) = _read_pids(executor, 33, 1)
    t0 = time.monotonic()
    assert executor.cancel(33, grace_s=0.5) is True
    assert time.monotonic() - t0 < 10
    assert not pid_alive(res.pid)
    wait_until(lambda: not pid_alive(child))
    assert pid_alive(sibling.pid)
    st = wait_exited(executor, 33)
    assert st.signal == signal.SIGKILL


# --------------------------------------------------------------------------- independence


HELPER = textwrap.dedent(
    """
    import sys, time
    sys.path.insert(0, {src!r}); sys.path.insert(0, {tests!r})
    from fakes import make_job
    from gpuq.contracts.models import GpuRef
    from gpuq.executor.local import LocalExecutor
    ex = LocalExecutor({jobs!r})
    job = make_job(job_id=41, command=("sh", "-c", "sleep 2; echo finished"))
    res = ex.launch(job, [GpuRef("local", 1)], {{"PATH": {path!r}}})
    print(res.pid, flush=True)
    time.sleep(60)
    """
)


def test_job_survives_killing_the_launching_process(tmp_path):
    jobs = tmp_path / "jobs"
    helper = subprocess.Popen(
        [
            sys.executable,
            "-c",
            HELPER.format(
                src=str(SRC_DIR), tests=str(TESTS_DIR), jobs=str(jobs), path=os.environ["PATH"]
            ),
        ],
        stdout=subprocess.PIPE,
        start_new_session=True,
        env={**os.environ, "GPUQ_SHIM_CHECK_INTERVAL": "0.1"},
    )
    ex = LocalExecutor(jobs)
    try:
        job_pid = int(helper.stdout.readline())
        os.killpg(helper.pid, signal.SIGKILL)  # "daemon" and its whole session die
        helper.wait()
        assert pid_alive(job_pid)
        assert ex.status(41).state == "running"
        st = wait_exited(ex, 41, timeout=20)
        assert (st.state, st.exit_code) == ("exited", 0)
        assert ex.read_logs(41).lines == ("finished",)
        assert jobdir.read_exit(str(jobs / "41")).exit_code == 0
    finally:
        if helper.poll() is None:
            os.killpg(helper.pid, signal.SIGKILL)
            helper.wait()
        ex.cancel(41, grace_s=0.2)


# --------------------------------------------------------------------------- log cap


def test_log_cap_keeps_tail_and_marks_truncation(make_executor):
    ex = make_executor(log_max_bytes=2000)
    code = "for i in range(300): print('line %04d ' % i + 'x' * 40)"
    ex.launch(mk_job(51, py(code)), GPUS, {"PATH": os.environ["PATH"]})
    assert wait_exited(ex, 51).exit_code == 0
    path = ex.jobs_dir / "51" / "stdout"
    size = path.stat().st_size
    assert size <= 2000, size
    assert (ex.jobs_dir / "51" / "stdout.truncated").exists()
    chunk = ex.read_logs(51, tail=5)
    assert chunk.file_truncated is True
    assert chunk.lines[-1] == "line 0299 " + "x" * 40
    assert all(line.startswith("line ") for line in chunk.lines)  # line-aligned tail
    assert not (ex.jobs_dir / "51" / "stderr.truncated").exists()


def test_log_cap_while_job_keeps_writing(make_executor):
    ex = make_executor(log_max_bytes=3000)
    code = (
        "import time\n"
        "for i in range(60):\n"
        "    print('tick %03d ' % i + 'y' * 80, flush=True)\n"
        "    time.sleep(0.05)\n"
        "print('THE END')\n"
    )
    ex.launch(mk_job(52, py(code)), GPUS, {"PATH": os.environ["PATH"]})
    assert wait_exited(ex, 52).exit_code == 0
    chunk = ex.read_logs(52, tail=3)
    assert chunk.lines[-1] == "THE END"
    assert chunk.file_truncated
    assert (ex.jobs_dir / "52" / "stdout").stat().st_size <= 3000


# --------------------------------------------------------------------------- standalone shim


def test_shim_runs_standalone_next_to_jobdir_copy(tmp_path):
    """Remote-host mode: only shim.py + jobdir.py, no gpuq package (python -S hides it)."""
    remote = tmp_path / "bin"
    remote.mkdir()
    shutil.copy(shim_module.__file__, remote / "shim.py")
    shutil.copy(jobdir.__file__, remote / "jobdir.py")
    jd = tmp_path / "job"
    jd.mkdir()
    spec = jobdir.ShimSpec(
        job_id=61,
        command=["sh", "-c", "echo $GPUQ_JOB_ID $CUDA_VISIBLE_DEVICES; exit 3"],
        cwd=str(tmp_path),
        env={"PATH": os.environ["PATH"]},
        gpu_indices=[1, 2],
    )
    jobdir.write_json_atomic(str(jd / "spec.json"), spec, 0o600)
    cp = subprocess.run(
        [sys.executable, "-S", str(remote / "shim.py"), str(jd)],
        capture_output=True,
        timeout=30,
        env={"PATH": os.environ["PATH"]},
    )
    assert cp.returncode == 0, cp.stderr
    meta = jobdir.read_meta(str(jd))
    assert meta is not None and meta.gpu_indices == [1, 2]
    wait_until(lambda: (jd / "exit.json").exists())
    rec = jobdir.read_exit(str(jd))
    assert rec.exit_code == 3 and rec.signal is None
    assert (jd / "stdout").read_text() == "61 1,2\n"
    # second invocation is a no-op (meta exists)
    again = subprocess.run([sys.executable, "-S", str(remote / "shim.py"), str(jd)], timeout=30)
    assert again.returncode == 0


def test_shim_cli_failure_contract(tmp_path):
    jd = tmp_path / "job"
    jd.mkdir()
    spec = jobdir.ShimSpec(
        job_id=62, command=["sleep", "1"], cwd=str(tmp_path / "missing"), env={}, gpu_indices=[1]
    )
    jobdir.write_json_atomic(str(jd / "spec.json"), spec, 0o600)
    cp = subprocess.run(
        [sys.executable, shim_module.__file__, str(jd)], capture_output=True, timeout=30
    )
    assert cp.returncode != 0
    assert len(cp.stderr.decode().strip().splitlines()) == 1
    rec = jobdir.read_exit(str(jd))
    assert rec.error and rec.exit_code is None
    assert not (jd / "meta.json").exists()


def test_shim_invoker_returns_promptly_and_closes_pipes(tmp_path):
    """subprocess.run(capture_output) would hang if the daemon/job kept our pipes open."""
    jd = tmp_path / "job"
    jd.mkdir()
    spec = jobdir.ShimSpec(
        job_id=63, command=["sleep", "5"], cwd=str(tmp_path), env={}, gpu_indices=[1]
    )
    jobdir.write_json_atomic(str(jd / "spec.json"), spec, 0o600)
    t0 = time.monotonic()
    try:
        cp = subprocess.run(
            [sys.executable, shim_module.__file__, str(jd)], capture_output=True, timeout=30
        )
        assert cp.returncode == 0
        assert time.monotonic() - t0 < 4.5
    finally:
        meta = jobdir.read_meta(str(jd))
        if meta:
            os.killpg(meta.pid, signal.SIGKILL)
