"""Core data types shared by the scheduler, executors, daemon and CLI.

Conventions
-----------
* Memory is always integer MiB.
* Timestamps are float seconds since the Unix epoch (``time.time()``), unless noted.
* A GPU is identified by ``GpuRef(host, index)``; its string form is ``"host:index"``
  (e.g. ``"local:1"``, ``"rtx5090:0"``). This is the only GPU notation used in output.
* All dataclasses are frozen; build modified copies with ``dataclasses.replace``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

# --------------------------------------------------------------------------- states


class JobState(StrEnum):
    PENDING = "PENDING"  # waiting for GPU resources (includes OOM-retry waits)
    BLOCKED = "BLOCKED"  # waiting for --after-ok dependencies
    RESERVED = "RESERVED"  # VRAM reserved, about to launch
    STARTING = "STARTING"  # shim launched, process starting
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    OOM = "OOM"
    CANCELLED = "CANCELLED"
    DEPENDENCY_FAILED = "DEPENDENCY_FAILED"


TERMINAL_STATES: frozenset[JobState] = frozenset(
    {
        JobState.COMPLETED,
        JobState.FAILED,
        JobState.OOM,
        JobState.CANCELLED,
        JobState.DEPENDENCY_FAILED,
    }
)
WAITING_STATES: frozenset[JobState] = frozenset({JobState.PENDING, JobState.BLOCKED})
# States that hold VRAM reservations.
ACTIVE_STATES: frozenset[JobState] = frozenset(
    {JobState.RESERVED, JobState.STARTING, JobState.RUNNING}
)
# Terminal states from which `gpuq retry` (or automatic OOM retry) may re-queue a job.
RETRYABLE_STATES: frozenset[JobState] = frozenset(
    {JobState.FAILED, JobState.OOM, JobState.CANCELLED, JobState.DEPENDENCY_FAILED}
)

_S = JobState
ALLOWED_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    _S.BLOCKED: frozenset({_S.PENDING, _S.CANCELLED, _S.DEPENDENCY_FAILED}),
    _S.PENDING: frozenset({_S.RESERVED, _S.CANCELLED}),
    # RESERVED -> PENDING: pre-launch GPU re-check failed, reservation dropped.
    _S.RESERVED: frozenset({_S.STARTING, _S.PENDING, _S.CANCELLED, _S.FAILED}),
    _S.STARTING: frozenset({_S.RUNNING, _S.COMPLETED, _S.FAILED, _S.OOM, _S.CANCELLED}),
    _S.RUNNING: frozenset({_S.COMPLETED, _S.FAILED, _S.OOM, _S.CANCELLED}),
    # Re-queue on retry (PENDING, or BLOCKED if dependencies are re-evaluated).
    _S.FAILED: frozenset({_S.PENDING, _S.BLOCKED}),
    _S.OOM: frozenset({_S.PENDING, _S.BLOCKED}),
    _S.CANCELLED: frozenset({_S.PENDING, _S.BLOCKED}),
    _S.DEPENDENCY_FAILED: frozenset({_S.PENDING, _S.BLOCKED}),
    _S.COMPLETED: frozenset(),
}


def can_transition(old: JobState, new: JobState) -> bool:
    return new in ALLOWED_TRANSITIONS[old]


# --------------------------------------------------------------------------- GPUs


@dataclass(frozen=True, order=True)
class GpuRef:
    """A managed GPU. Equality/hash use (host, index) only."""

    host: str
    index: int

    def __str__(self) -> str:
        return f"{self.host}:{self.index}"

    @classmethod
    def parse(cls, text: str) -> GpuRef:
        host, _, idx = text.rpartition(":")
        if not host or not idx.isdigit():
            raise ValueError(f"invalid GPU ref {text!r}; expected 'host:index'")
        return cls(host, int(idx))


@dataclass(frozen=True)
class ProcInfo:
    """A process using GPU memory.

    ``start_time`` is the process start time in clock ticks since boot (field 22 of
    ``/proc/<pid>/stat``); together with the host boot_id it disambiguates PID reuse.
    ``job_id`` is filled by process attribution (``Executor.attribute_processes``);
    ``None`` means an external (unmanaged) process.
    """

    pid: int
    used_mib: int
    start_time: int | None = None
    job_id: int | None = None


@dataclass(frozen=True)
class GpuSnapshot:
    ref: GpuRef
    uuid: str | None
    model: str
    total_mib: int
    used_mib: int
    free_mib: int
    processes: tuple[ProcInfo, ...] = ()
    ok: bool = True  # False: query failed -> never place new jobs on this GPU
    ts: float = 0.0
    error: str | None = None


# --------------------------------------------------------------------------- jobs


@dataclass(frozen=True)
class RetryPolicy:
    oom_retry: bool = True
    max_oom_retries: int = 1
    multiplier: float = 1.25


@dataclass(frozen=True)
class JobSpec:
    """What the user submitted. Immutable after submission."""

    command: tuple[str, ...]
    cwd: str
    env: dict[str, str]  # captured at submit; GPU vars are overridden at launch
    project: str
    name: str | None = None
    gpus: int = 1
    vram_mib: int | None = None  # declared peak VRAM per GPU; None when vram_auto
    vram_auto: bool = False
    margin: float | None = None  # None -> config memory.reservation_margin
    host: str | None = None  # pin to a host
    after_ok: tuple[int, ...] = ()
    urgent: bool = False
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    idempotency_key: str | None = None
    profile_key: str | None = None  # None -> name
    git_head: str | None = None
    git_dirty: bool | None = None


@dataclass(frozen=True)
class Job:
    id: int
    spec: JobSpec
    state: JobState
    submitted_at: float
    estimated_peak_mib: int  # resolved per-GPU peak estimate (declared or from profile)
    margin: float  # resolved margin
    reserved_mib_per_gpu: int  # authoritative reservation size (after OOM bumps)
    pending_since: float | None = None  # when it last entered PENDING/BLOCKED
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    assigned: tuple[GpuRef, ...] = ()
    retry_count: int = 0
    observed_peak_mib: int | None = None  # max per-GPU peak observed for this run
    urgent: bool = False  # may be set later via `gpuq urgent ID`
    state_uncertain: bool = False  # flag, not a state (PLAN §11)
    host_unreachable: bool = False
    failure_reason: str | None = None


def compute_reserved_mib(peak_mib: int, margin: float) -> int:
    """Reserved = ceil(peak * (1 + margin))."""
    if peak_mib < 0 or margin < 0:
        raise ValueError("peak and margin must be non-negative")
    return int(math.ceil(peak_mib * (1.0 + margin)))


@dataclass(frozen=True)
class Reservation:
    """VRAM reservation of an active job on one GPU.

    ``current_mib`` is the memory currently attributed to the job's processes on this GPU
    (0 if unknown/not started); ``peak_mib`` the max observed so far.
    """

    job_id: int
    gpu: GpuRef
    reserved_mib: int
    current_mib: int = 0
    peak_mib: int = 0
    attribution_reliable: bool = True  # False -> treat current as 0 (conservative)


# --------------------------------------------------------------------------- scheduler I/O

PlacementPolicy = Literal["unified_pool", "local_first"]
DrainReason = Literal["starvation", "urgent"]
SolverKind = Literal["cp_sat_optimal", "cp_sat_feasible", "bfd", "none"]


@dataclass(frozen=True)
class SchedulerParams:
    placement_policy: PlacementPolicy = "unified_pool"
    solver_timeout_s: float = 1.0
    drain_enabled: bool = True
    drain_after_s: float = 6 * 3600
    stagger_stable_s: float = 20.0
    stagger_max_wait_s: float = 120.0
    host_preference: tuple[str, ...] = ("local",)  # earlier = preferred (tie-break only)


@dataclass(frozen=True)
class StartupInfo:
    """A recently launched job on a GPU, for startup stagger (PLAN §8.6).

    ``vram_last_changed_at``: last time the job's attributed VRAM on this GPU changed
    noticeably (daemon decides the threshold). ``None`` if no VRAM observed yet.
    """

    gpu: GpuRef
    job_id: int
    launched_at: float
    vram_last_changed_at: float | None
    still_starting: bool  # job state is RESERVED/STARTING


@dataclass(frozen=True)
class Drain:
    job_id: int
    gpus: tuple[GpuRef, ...]
    reason: DrainReason
    since: float


@dataclass(frozen=True)
class SchedulerInput:
    now: float
    gpus: tuple[GpuSnapshot, ...]  # managed (allowlisted) GPUs only, incl. failed ones
    safety_buffer_mib: dict[str, int]  # per host
    active_reservations: tuple[Reservation, ...]  # for RESERVED/STARTING/RUNNING jobs
    waiting_jobs: tuple[Job, ...]  # PENDING and BLOCKED jobs
    dependency_states: dict[int, JobState]  # state of every job referenced by after_ok
    dependency_hosts: dict[int, str]  # host each finished/active dependency ran on
    project_hosts: dict[str, frozenset[str]]  # hosts each project may run on
    startups: tuple[StartupInfo, ...] = ()
    previous_drains: tuple[Drain, ...] = ()
    params: SchedulerParams = field(default_factory=SchedulerParams)


@dataclass(frozen=True)
class Placement:
    job_id: int
    gpus: tuple[GpuRef, ...]
    reserved_mib_per_gpu: int


@dataclass(frozen=True)
class StateChange:
    """A non-placement transition decided by the engine (dependency handling)."""

    job_id: int
    new_state: JobState  # PENDING (deps satisfied) or DEPENDENCY_FAILED
    reason: str


@dataclass(frozen=True)
class GpuShortfall:
    gpu: GpuRef
    effective_free_mib: int
    needed_mib: int
    reason: str | None = None  # e.g. "drained for job 12", "host not enabled for project"


@dataclass(frozen=True)
class Explanation:
    """Why a waiting job was not placed (rendered by `gpuq explain`)."""

    job_id: int
    state: JobState
    summary: str  # one line, e.g. "needs 66.0G reserved on 1 GPU"
    gpus: tuple[GpuShortfall, ...] = ()
    notes: tuple[str, ...] = ()  # e.g. "drain kicks in after 6h", "waiting for job 1001"


@dataclass(frozen=True)
class SchedulerOutput:
    placements: tuple[Placement, ...]
    drains: tuple[Drain, ...]
    state_changes: tuple[StateChange, ...]
    explanations: dict[int, Explanation]
    solver: SolverKind = "none"


# --------------------------------------------------------------------------- executor I/O

ExecRunState = Literal["running", "exited", "gone", "unknown"]


@dataclass(frozen=True)
class LaunchResult:
    pid: int  # job leader pid (session leader)
    start_time: int | None  # clock ticks since boot
    boot_id: str
    launched_at: float


@dataclass(frozen=True)
class ExecStatus:
    """Result of checking a launched job.

    * running: shim/job alive (verified by pid + start_time on the same boot).
    * exited:  exit record found; ``exit_code``/``signal`` set (may both be None if the
               launch itself failed; then ``reason`` explains).
    * gone:    definitely not running and no exit record (e.g. reboot detected via
               boot_id mismatch). Reservation may be released.
    * unknown: cannot tell (host unreachable, unreadable files). Keep reservation.
    """

    state: ExecRunState
    exit_code: int | None = None
    signal: int | None = None
    reason: str | None = None
    finished_at: float | None = None  # exited: when the job ended (host clock; may be skewed)


@dataclass(frozen=True)
class LogChunk:
    lines: tuple[str, ...]
    truncated_lines: int = 0  # lines omitted before the returned tail
    file_truncated: bool = False  # log hit the size cap; head was dropped
    note: str | None = None  # e.g. "... 1,240 more lines (gpuq logs 7 --tail 2000)"
