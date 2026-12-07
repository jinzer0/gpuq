"""Component interfaces. Implementations live in their owning task's modules.

Owners:
* ``Engine``      — task A (``gpuq.scheduler``)
* ``Executor``    — task B (local, ``gpuq.executor.local``), task C (remote)
* ``GpuBackend``  — task D (NVML, ``gpuq.monitor.nvml``), task C (remote)
* daemon/storage  — task D (no shared protocol; D owns the DB)
* CLI             — task E (talks to the daemon only via ``gpuq.contracts.ipc``)

Integration (wiring real implementations into the daemon) is done by the coordinator.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from gpuq.contracts.models import (
    ExecStatus,
    GpuRef,
    GpuSnapshot,
    Job,
    LaunchResult,
    LogChunk,
    ProcInfo,
    SchedulerInput,
    SchedulerOutput,
)


@runtime_checkable
class Engine(Protocol):
    """Pure placement logic. No IO, no clock reads (use ``inp.now``), deterministic."""

    def plan(self, inp: SchedulerInput) -> SchedulerOutput: ...


@runtime_checkable
class GpuBackend(Protocol):
    """GPU state source for one host."""

    host: str

    def snapshot(self) -> list[GpuSnapshot]:
        """Snapshots of the host's managed GPUs only (allowlist enforced here).

        Never raises for per-GPU failures: return ``ok=False`` snapshots instead.
        Raises ``GpuqError(HOST_UNREACHABLE)`` only if the whole host cannot be queried.
        ``ProcInfo.job_id`` may be left ``None``; the daemon attributes processes via
        ``Executor.attribute_processes``. (The remote backend may pre-fill it.)
        """
        ...


LogStream = Literal["stdout", "stderr"]


@runtime_checkable
class Executor(Protocol):
    """Launches and tracks jobs on one host via the shim (see ``gpuq.contracts.jobdir``)."""

    host: str

    def launch(self, job: Job, gpus: Sequence[GpuRef], env: dict[str, str]) -> LaunchResult:
        """Start the job detached from the daemon. ``env`` is the final policy-applied
        environment (secrets included; never logged). The shim additionally enforces
        GPUQ_JOB_ID / CUDA_DEVICE_ORDER / CUDA_VISIBLE_DEVICES / PYTHONUNBUFFERED.
        Must be idempotent per job id (a second call for an already-launched job returns
        the existing launch info instead of starting a duplicate).
        Raises ``GpuqError(LAUNCH_FAILED)`` if no process was created.
        """
        ...

    def status(self, job_id: int) -> ExecStatus: ...

    def cancel(self, job_id: int, grace_s: float = 10.0) -> bool:
        """SIGTERM the job's session, SIGKILL after ``grace_s``, then clean up stray
        processes tagged with this job id (same owner + verified start time only).
        Returns True when no process of the job remains. Idempotent."""
        ...

    def read_logs(
        self,
        job_id: int,
        stream: LogStream = "stdout",
        tail: int | None = 50,
        grep: str | None = None,
        raw: bool = False,
    ) -> LogChunk:
        """``raw=False`` collapses carriage-return progress bars to their final state and
        cuts overlong lines (PLAN §13A.6)."""
        ...

    def attribute_processes(self, procs: Sequence[ProcInfo]) -> list[ProcInfo]:
        """Fill ``job_id`` for processes belonging to gpuq jobs on this host
        (GPUQ_JOB_ID env tag first, session id second). Unknown -> ``job_id=None``."""
        ...

    def cleanup(self, job_id: int) -> None:
        """Delete the job directory (logs included). Only for finished jobs."""
        ...
