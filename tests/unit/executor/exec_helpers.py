"""Helpers for executor tests (real processes only; no GPU)."""

from __future__ import annotations

import dataclasses
import sys
import time

from fakes import make_job

from gpuq.contracts.models import GpuRef
from gpuq.executor.local import LocalExecutor

GPUS = (GpuRef("local", 1),)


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
