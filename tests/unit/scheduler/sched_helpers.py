"""Builders shared by the scheduler unit tests."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from fakes import make_job, make_snapshot

from gpuq.contracts.models import (
    GpuRef,
    GpuSnapshot,
    Job,
    JobState,
    Reservation,
    SchedulerInput,
    SchedulerOutput,
    SchedulerParams,
)

NOW = 1_000_000.0
G = 1024


def gpu(host: str = "local", index: int = 1, free_g: float = 180, total_g: float = 180, **kw):
    """Snapshot with ``free_g`` GiB free (``total_g`` GiB total)."""
    total = int(total_g * G)
    return make_snapshot(host, index, total_mib=total, used_mib=total - int(free_g * G), **kw)


def job(
    job_id: int,
    peak_g: float = 10,
    waited_s: float = 0.0,
    margin: float = 0.0,
    **kw,
) -> Job:
    """PENDING job that has waited ``waited_s`` seconds at NOW."""
    return make_job(
        job_id,
        peak_mib=int(peak_g * G),
        margin=margin,
        submitted_at=NOW - waited_s,
        pending_since=NOW - waited_s,
        **kw,
    )


def inp(
    gpus: Sequence[GpuSnapshot],
    jobs: Iterable[Job] = (),
    *,
    reservations: Sequence[Reservation] = (),
    project_hosts: dict | None = None,
    safety: dict[str, int] | None = None,
    dependency_states: dict | None = None,
    dependency_hosts: dict | None = None,
    params: SchedulerParams | None = None,
    now: float = NOW,
    **kw,
) -> SchedulerInput:
    hosts = {g.ref.host for g in gpus}
    return SchedulerInput(
        now=now,
        gpus=tuple(gpus),
        safety_buffer_mib=safety if safety is not None else {h: 0 for h in hosts},
        active_reservations=tuple(reservations),
        waiting_jobs=tuple(jobs),
        dependency_states=dependency_states or {},
        dependency_hosts=dependency_hosts or {},
        project_hosts=project_hosts if project_hosts is not None else {"proj": frozenset(hosts)},
        params=params or SchedulerParams(),
        **kw,
    )


def params(**kw) -> SchedulerParams:
    return SchedulerParams(**kw)


def placed(out: SchedulerOutput) -> dict[int, tuple[str, ...]]:
    return {p.job_id: tuple(str(g) for g in p.gpus) for p in out.placements}


def blocked_job(job_id: int, after: Sequence[int], **kw) -> Job:
    return job(job_id, state=JobState.BLOCKED, after_ok=after, **kw)


def ref(text: str) -> GpuRef:
    return GpuRef.parse(text)


def check_plan(i: SchedulerInput, out: SchedulerOutput) -> None:
    """Independent validity check of a plan (re-derives effective free from scratch)."""
    free = {}
    for s in i.gpus:
        pend = sum(
            max(0, r.reserved_mib - (r.current_mib if r.attribution_reliable else 0))
            for r in i.active_reservations
            if r.gpu == s.ref
        )
        free[s.ref] = max(0, s.free_mib - pend - i.safety_buffer_mib.get(s.ref.host, 0))
    ok = {s.ref: s.ok for s in i.gpus}
    jobs = {j.id: j for j in i.waiting_jobs}
    seen: set[int] = set()
    per_gpu: dict[GpuRef, int] = {}
    for p in out.placements:
        assert p.job_id not in seen
        seen.add(p.job_id)
        j = jobs[p.job_id]
        assert j.state == JobState.PENDING
        assert len(p.gpus) == j.spec.gpus and len(set(p.gpus)) == len(p.gpus)
        assert len({g.host for g in p.gpus}) == 1
        allowed = i.project_hosts.get(j.spec.project, frozenset({"local"}))
        for g in p.gpus:
            assert ok[g], f"{g} not ok"
            assert g.host in allowed
            assert j.spec.host in (None, g.host)
            assert p.reserved_mib_per_gpu == j.reserved_mib_per_gpu
            per_gpu[g] = per_gpu.get(g, 0) + 1
            free[g] -= p.reserved_mib_per_gpu
    assert all(v >= 0 for v in free.values()), free
    assert all(n <= 1 for n in per_gpu.values()), per_gpu
