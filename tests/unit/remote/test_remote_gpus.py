"""nvidia-smi parsing, process attribution and RemoteGpuBackend."""

from __future__ import annotations

import os
import sys

import pytest
from remote_support import (
    AGENT,
    GPU_CSV_NORMAL,
    FailingTransport,
    LocalTransport,
    make_fake_smi,
    wait_until,
)

from gpuq.contracts import jobdir
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import GpuRef
from gpuq.monitor.remote import RemoteGpuBackend

UUID0 = "GPU-11111111-aaaa-bbbb-cccc-000000000001"
UUID1 = "GPU-22222222-aaaa-bbbb-cccc-000000000002"


def test_gpus_normal_and_allowlist(tmp_path, agent_cli):
    smi = make_fake_smi(tmp_path / "smi", GPU_CSV_NORMAL, f"{UUID0}, 4242424, 1000\n")
    rc, d = agent_cli("gpus", "--indices", "0", smi=str(smi))
    assert rc == 0
    assert [g["index"] for g in d["gpus"]] == [0]  # indices 1 and 2 are filtered out
    g = d["gpus"][0]
    assert g["ok"] is True
    assert (g["uuid"], g["name"]) == (UUID0, "NVIDIA GeForce RTX 5090")
    assert (g["total_mib"], g["used_mib"], g["free_mib"]) == (32607, 1234, 30900)
    # PID does not exist on this host: reported, but unattributed and without start time
    assert g["processes"] == [
        {"pid": 4242424, "used_mib": 1000, "start_time": None, "job_id": None}
    ]


def test_gpus_multiple_indices_and_processes(tmp_path, agent_cli):
    apps = f"{UUID0}, 4242421, 500\n{UUID0}, 4242422, 700\n{UUID1}, 4242423, 9000\n"
    smi = make_fake_smi(tmp_path / "smi", GPU_CSV_NORMAL, apps)
    rc, d = agent_cli("gpus", "--indices", "0,1", smi=str(smi))
    assert rc == 0
    by_idx = {g["index"]: g for g in d["gpus"]}
    assert sorted(by_idx) == [0, 1]
    assert [p["pid"] for p in by_idx[0]["processes"]] == [4242421, 4242422]
    assert [p["used_mib"] for p in by_idx[1]["processes"]] == [9000]


def test_gpus_not_available_values(tmp_path, agent_cli):
    csv_text = (
        f"0, {UUID0}, NVIDIA GeForce RTX 5090, [N/A], [N/A], [N/A]\n"
        f"1, {UUID1}, NVIDIA GeForce RTX 5090, 32607, 100, 32500\n"
    )
    apps = f"{UUID1}, 4242424, [N/A]\n"
    smi = make_fake_smi(tmp_path / "smi", csv_text, apps)
    rc, d = agent_cli("gpus", "--indices", "0,1", smi=str(smi))
    assert rc == 0
    g0, g1 = d["gpus"]
    assert g0["ok"] is False and "N/A" in g0["error"]
    assert g1["ok"] is True
    assert g1["processes"][0]["used_mib"] == 0  # [N/A] process memory is reported as 0


def test_gpus_unknown_index_is_not_ok(tmp_path, agent_cli):
    smi = make_fake_smi(tmp_path / "smi", GPU_CSV_NORMAL)
    rc, d = agent_cli("gpus", "--indices", "5", smi=str(smi))
    assert rc == 0
    assert d["gpus"][0]["ok"] is False and "not found" in d["gpus"][0]["error"]


def test_gpus_nvidia_smi_failure_marks_each_gpu(tmp_path, agent_cli):
    smi = make_fake_smi(tmp_path / "smi", "", gpu_rc=9)
    rc, d = agent_cli("gpus", "--indices", "0,1", smi=str(smi))
    assert rc == 0
    assert [g["ok"] for g in d["gpus"]] == [False, False]
    assert "exit 9" in d["gpus"][0]["error"]


def test_gpus_process_query_failure_marks_gpus_not_ok(tmp_path, agent_cli):
    smi = make_fake_smi(tmp_path / "smi", GPU_CSV_NORMAL, apps_rc=3)
    rc, d = agent_cli("gpus", "--indices", "0", smi=str(smi))
    assert rc == 0 and d["gpus"][0]["ok"] is False


def test_gpus_binary_missing_is_top_level_error(agent_cli):
    rc, d = agent_cli("gpus", "--indices", "0", smi="/nonexistent/nvidia-smi")
    assert rc != 0
    assert d["error"]["code"] == "NVIDIA_SMI_MISSING"
    assert d["error"]["hint"]


def test_gpus_attributes_job_id_from_env_tag(tmp_path, agent_cli, spawn):
    env = dict(os.environ, GPUQ_JOB_ID="77")
    tagged = spawn([sys.executable, "-c", "import time; time.sleep(60)"], env=env)
    plain = spawn([sys.executable, "-c", "import time; time.sleep(60)"])
    apps = f"{UUID0}, {tagged.pid}, 1500\n{UUID0}, {plain.pid}, 800\n"
    smi = make_fake_smi(tmp_path / "smi", GPU_CSV_NORMAL, apps)
    wait_until(lambda: jobdir.proc_start_time(tagged.pid) and jobdir.proc_start_time(plain.pid))
    rc, d = agent_cli("gpus", "--indices", "0", smi=str(smi))
    assert rc == 0
    procs = {p["pid"]: p for p in d["gpus"][0]["processes"]}
    assert procs[tagged.pid]["job_id"] == 77
    assert procs[plain.pid]["job_id"] is None
    assert procs[tagged.pid]["start_time"] == jobdir.proc_start_time(tagged.pid)


def test_gpus_attributes_by_session_when_untagged(tmp_path, jobs_dir, agent_cli, spawn):
    """A process that lost the env tag is still attributed through the job's session id."""
    untagged_env = {k: v for k, v in os.environ.items() if k != "GPUQ_JOB_ID"}
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    leader = spawn(sleeper, env=untagged_env, start_new_session=True)  # sid == pid
    other = spawn(sleeper, env=untagged_env, start_new_session=True)  # unrelated session
    wait_until(lambda: jobdir.proc_start_time(leader.pid) and jobdir.proc_start_time(other.pid))
    job_dir = jobs_dir / "31"
    job_dir.mkdir(parents=True)
    meta = jobdir.JobMeta(
        job_id=31,
        pid=leader.pid,
        pid_start_time=jobdir.proc_start_time(leader.pid),
        shim_pid=leader.pid,
        shim_start_time=jobdir.proc_start_time(leader.pid),
        boot_id=jobdir.boot_id(),
        launched_at=jobdir.now(),
    )
    jobdir.write_json_atomic(str(job_dir / jobdir.META_FILE), meta)
    apps = f"{UUID0}, {leader.pid}, 1500\n{UUID0}, {other.pid}, 10\n"
    smi = make_fake_smi(tmp_path / "smi", GPU_CSV_NORMAL, apps)
    rc, d = agent_cli("gpus", "--indices", "0", smi=str(smi))
    assert rc == 0
    procs = {p["pid"]: p["job_id"] for p in d["gpus"][0]["processes"]}
    assert procs == {leader.pid: 31, other.pid: None}


# ----------------------------------------------------------------- RemoteGpuBackend


def test_backend_snapshot_prefills_job_id(tmp_path, jobs_dir, spawn):
    env = dict(os.environ, GPUQ_JOB_ID="12")
    p = spawn([sys.executable, "-c", "import time; time.sleep(60)"], env=env)
    wait_until(lambda: jobdir.proc_start_time(p.pid))
    smi = make_fake_smi(tmp_path / "smi", GPU_CSV_NORMAL, f"{UUID0}, {p.pid}, 2048\n")
    backend = RemoteGpuBackend(
        "rtx5090",
        "rtx5090",
        str(AGENT),
        [0],
        transport=LocalTransport(jobs_dir, smi),
    )
    snaps = backend.snapshot()
    assert len(snaps) == 1
    s = snaps[0]
    assert s.ref == GpuRef("rtx5090", 0) and s.ok
    assert (s.total_mib, s.used_mib, s.free_mib) == (32607, 1234, 30900)
    assert s.uuid == UUID0 and s.model == "NVIDIA GeForce RTX 5090"
    assert [(x.pid, x.used_mib, x.job_id) for x in s.processes] == [(p.pid, 2048, 12)]
    assert s.processes[0].start_time == jobdir.proc_start_time(p.pid)


def test_backend_only_returns_allowlisted_gpus(tmp_path, jobs_dir):
    smi = make_fake_smi(tmp_path / "smi", GPU_CSV_NORMAL)
    backend = RemoteGpuBackend(
        "rtx5090", "rtx5090", str(AGENT), [1], transport=LocalTransport(jobs_dir, smi)
    )
    assert [s.ref.index for s in backend.snapshot()] == [1]


def test_backend_per_gpu_failure_is_not_ok_snapshot(tmp_path, jobs_dir):
    csv_text = f"0, {UUID0}, NVIDIA GeForce RTX 5090, [N/A], [N/A], [N/A]\n"
    smi = make_fake_smi(tmp_path / "smi", csv_text)
    backend = RemoteGpuBackend(
        "rtx5090", "rtx5090", str(AGENT), [0], transport=LocalTransport(jobs_dir, smi)
    )
    (s,) = backend.snapshot()
    assert not s.ok and s.error


def test_backend_missing_nvidia_smi_gives_not_ok_snapshots(jobs_dir):
    backend = RemoteGpuBackend(
        "rtx5090", "rtx5090", str(AGENT), [0], transport=LocalTransport(jobs_dir)
    )
    (s,) = backend.snapshot()
    assert not s.ok and "not found" in s.error


def test_backend_host_unreachable_raises():
    backend = RemoteGpuBackend(
        "rtx5090", "rtx5090", str(AGENT), [0], transport=FailingTransport("timed out")
    )
    with pytest.raises(GpuqError) as ei:
        backend.snapshot()
    assert ei.value.code == ErrorCode.HOST_UNREACHABLE


def test_backend_is_gpu_backend_protocol(jobs_dir):
    from gpuq.contracts.protocols import GpuBackend

    backend = RemoteGpuBackend("rtx5090", "rtx5090", str(AGENT), [0], transport=FailingTransport())
    assert isinstance(backend, GpuBackend)
