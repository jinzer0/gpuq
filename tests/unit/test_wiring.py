"""Coordinator-owned: wiring adapters, job-dir rotation, agent rotate/cleanup of attempts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from fakes import FakeExecutor, make_job

from gpuq.config import config_from_dict
from gpuq.contracts import jobdir
from gpuq.contracts.models import ExecStatus, GpuRef
from gpuq.wiring import RemoteProjectExecutor, RetryAwareExecutor, remote_cwd, remote_env

AGENT = Path(__file__).resolve().parents[2] / "src/gpuq/agent/gpuq_agent.py"


def test_remote_env_filters_local_specifics():
    env = {
        "PATH": "/home/me/conda/bin",
        "CONDA_PREFIX": "/x",
        "HOME": "/home/me",
        "HF_TOKEN": "t",
        "WANDB_PROJECT": "p",
        "MY_API_KEY": "k",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONPATH": "/local",
    }
    out = remote_env(env, "/opt/venv/bin/python")
    assert out["PATH"].startswith("/opt/venv/bin:")
    assert {"HF_TOKEN", "WANDB_PROJECT", "MY_API_KEY", "CUDA_VISIBLE_DEVICES"} <= set(out)
    assert not {"CONDA_PREFIX", "HOME", "PYTHONPATH"} & set(out)


def test_remote_cwd_mapping():
    assert remote_cwd("/l/proj/sub", "/l/proj", "/r/proj") == "/r/proj/sub"
    assert remote_cwd("/elsewhere", "/l/proj", "/r/proj") == "/r/proj"
    assert remote_cwd("/same", None, None) == "/same"


def test_remote_project_executor_maps_command():
    cfg = config_from_dict(
        {
            "projects": {
                "p": {
                    "local": {"working_directory": "/l/p"},
                    "rtx5090": {
                        "enabled": True,
                        "working_directory": "/r/p",
                        "python": "/r/venv/bin/python",
                    },
                }
            }
        }
    )
    inner = FakeExecutor("rtx5090")
    ex = RemoteProjectExecutor(inner, cfg)
    job = make_job(1, project="p", command=("python", "train.py"))
    job = job.__class__(
        **{**job.__dict__, "spec": job.spec.__class__(**{**job.spec.__dict__, "cwd": "/l/p/exp"})}
    )
    ex.launch(job, [GpuRef("rtx5090", 0)], {"PATH": "/x", "HF_TOKEN": "t"})
    run = inner.runs[1]
    assert run.job.spec.command == ("/r/venv/bin/python", "train.py")
    assert run.job.spec.cwd == "/r/p/exp"
    assert "HF_TOKEN" in run.env and run.env["PATH"].startswith("/r/venv/bin")


class _RotSpy(FakeExecutor):
    def __init__(self):
        super().__init__()
        self.rotated = []

    def rotate(self, job_id):
        self.rotated.append(job_id)
        self.runs.pop(job_id, None)


def test_retry_aware_rotates_only_finished_runs():
    inner = _RotSpy()
    ex = RetryAwareExecutor(inner)
    job = make_job(5)
    ex.launch(job, [GpuRef("local", 1)], {})  # fresh: status gone -> rotate no-op
    inner.runs[5].status = ExecStatus("running")
    ex.launch(job, [GpuRef("local", 1)], {})  # running: never rotate (idempotent launch)
    assert inner.rotated == [5]
    inner.finish(5, exit_code=1)
    ex.launch(job, [GpuRef("local", 1)], {})
    assert inner.rotated == [5, 5] and len(inner.launch_calls) == 3


def test_rotate_job_dir(tmp_path):
    d = tmp_path / "7"
    d.mkdir()
    assert jobdir.rotate_job_dir(str(tmp_path), 7).endswith("failed/7.a1")
    d.mkdir()
    assert jobdir.rotate_job_dir(str(tmp_path), 7).endswith("failed/7.a2")
    assert [Path(p).name for p in jobdir.attempt_dirs(str(tmp_path), 7)] == ["7.a1", "7.a2"]
    assert jobdir.rotate_job_dir(str(tmp_path), 7) is None
    assert jobdir.is_attempt_dir_name("7.a2") and not jobdir.is_attempt_dir_name("7")


def _agent(jobs, *args):
    p = subprocess.run(
        [sys.executable, str(AGENT), "--jobs-dir", str(jobs), *args],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return p.returncode, json.loads(p.stdout)


def _finished_dir(jobs, name, finished_at):
    d = jobs / name
    d.mkdir(parents=True)
    rec = jobdir.ExitRecord(
        job_id=int(Path(name).name.split(".")[0]), exit_code=0, signal=None, finished_at=finished_at
    )
    jobdir.write_json_atomic(str(d / jobdir.EXIT_FILE), rec)
    return d


def test_agent_rotate_and_cleanup_attempts(tmp_path):
    jobs = tmp_path / "jobs"
    _finished_dir(jobs, "9", 1.0)
    rc, out = _agent(jobs, "rotate", "--job-id", "9")
    assert rc == 0 and out["rotated"].endswith("failed/9.a1")
    _finished_dir(jobs, "9", 1.0)
    rc, out = _agent(jobs, "cleanup", "--job-id", "9")
    assert rc == 0 and os.listdir(jobs) == ["failed"] and not os.listdir(jobs / "failed")
    _finished_dir(jobs, "failed/4.a1", 1.0)  # old attempt
    _finished_dir(jobs, "failed/5.a1", 4e9)  # recent attempt (far future)
    rc, out = _agent(jobs, "cleanup", "--older-than-days", "30")
    assert rc == 0 and sorted(os.listdir(jobs / "failed")) == ["5.a1"]
