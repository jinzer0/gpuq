"""Effective free VRAM per GPU and static (round-independent) job/GPU eligibility.

PLAN §7.3::

    Pending Reservation = Σ max(0, Reserved - Current')        (active jobs on the GPU)
    Effective Free      = max(0, Physical Free - Pending Reservation - Safety Buffer(host))

``Current' = current_mib`` if the reservation's attribution is reliable, else ``0``
(conservative: the whole reservation is treated as still unused). Physical free already
contains the actual usage of running jobs, so only the *unused* part of a reservation is
subtracted - actual usage is never subtracted twice.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from gpuq.contracts.models import GpuRef, Job, SchedulerInput

# Hosts a project may use when it has no entry in ``SchedulerInput.project_hosts``.
# (Safe default: unknown projects are local-only. If no "local" GPU exists, nothing is
# eligible and the job simply waits with an explanation.)
DEFAULT_PROJECT_HOSTS: frozenset[str] = frozenset({"local"})


@dataclass(frozen=True)
class GpuState:
    ref: GpuRef
    ok: bool
    total_mib: int
    free_mib: int  # physical free (NVML)
    pending_reservation_mib: int
    safety_buffer_mib: int
    effective_free_mib: int  # 0 when not ok
    error: str | None = None

    @property
    def capacity_mib(self) -> int:
        """Largest reservation this GPU could ever hold (empty GPU minus safety buffer)."""
        return max(0, self.total_mib - self.safety_buffer_mib)


def pending_reservations(inp: SchedulerInput) -> dict[GpuRef, int]:
    """Per GPU: Σ max(0, reserved - current') over the active reservations."""
    out: dict[GpuRef, int] = defaultdict(int)
    for r in inp.active_reservations:
        current = r.current_mib if r.attribution_reliable else 0
        out[r.gpu] += max(0, r.reserved_mib - max(0, current))
    return dict(out)


def compute_gpu_states(inp: SchedulerInput) -> dict[GpuRef, GpuState]:
    pending = pending_reservations(inp)
    states: dict[GpuRef, GpuState] = {}
    for snap in inp.gpus:
        buf = max(0, inp.safety_buffer_mib.get(snap.ref.host, 0))
        pend = pending.get(snap.ref, 0)
        eff = max(0, snap.free_mib - pend - buf) if snap.ok else 0
        states[snap.ref] = GpuState(
            ref=snap.ref,
            ok=snap.ok,
            total_mib=snap.total_mib,
            free_mib=snap.free_mib,
            pending_reservation_mib=pend,
            safety_buffer_mib=buf,
            effective_free_mib=eff,
            error=snap.error,
        )
    return states


@dataclass(frozen=True)
class Candidate:
    """A PENDING job with everything the engine needs to place it.

    ``eligible`` lists the GPUs that pass every *static* filter (GPU ok, project host
    allowlist, host pin, dependency host pinning). ``static_reasons`` explains every
    GPU that does not. ``hard_block`` is set when the job cannot be placed anywhere
    regardless of capacity (e.g. dependencies ran on different hosts).
    """

    job: Job
    n_gpus: int
    reserved_mib: int  # per GPU, authoritative (Job.reserved_mib_per_gpu)
    value: int  # estimated_peak_mib * gpus  (primary objective term)
    wait_s: float
    eligible: tuple[GpuRef, ...]
    static_reasons: dict[GpuRef, str] = field(default_factory=dict)
    hard_block: str | None = None

    @property
    def job_id(self) -> int:
        return self.job.id


def wait_seconds(job: Job, now: float) -> float:
    since = job.pending_since if job.pending_since is not None else job.submitted_at
    return max(0.0, now - since)


def build_candidate(
    job: Job,
    inp: SchedulerInput,
    states: dict[GpuRef, GpuState],
    pinned_host: str | None = None,
    hard_block: str | None = None,
) -> Candidate:
    allowed = inp.project_hosts.get(job.spec.project, DEFAULT_PROJECT_HOSTS)
    eligible: list[GpuRef] = []
    reasons: dict[GpuRef, str] = {}
    for ref in sorted(states):
        st = states[ref]
        host = ref.host
        if host not in allowed:
            reasons[ref] = f"host '{host}' not enabled for project '{job.spec.project}'"
        elif job.spec.host is not None and job.spec.host != host:
            reasons[ref] = f"pinned to host {job.spec.host}"
        elif pinned_host is not None and pinned_host != host:
            reasons[ref] = f"dependencies ran on host '{pinned_host}' (--after-ok pins the host)"
        elif not st.ok:
            reasons[ref] = "gpu query failed"
        else:
            eligible.append(ref)
    if hard_block is not None:
        eligible = []
    n = max(1, job.spec.gpus)
    return Candidate(
        job=job,
        n_gpus=n,
        reserved_mib=job.reserved_mib_per_gpu,
        value=job.estimated_peak_mib * n,
        wait_s=wait_seconds(job, inp.now),
        eligible=tuple(eligible),
        static_reasons=reasons,
        hard_block=hard_block,
    )
