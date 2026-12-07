"""Structured "why is this job waiting" explanations (PLAN §13A.5)."""

from __future__ import annotations

from dataclasses import dataclass, field

from gpuq.contracts.models import (
    Explanation,
    GpuRef,
    GpuShortfall,
    JobState,
    Placement,
    SchedulerInput,
)
from gpuq.contracts.units import format_duration, format_mib
from gpuq.scheduler.dependencies import DependencyResult
from gpuq.scheduler.reservation import Candidate, GpuState
from gpuq.scheduler.stagger import StaggerBlock


@dataclass
class ExplainContext:
    inp: SchedulerInput
    states: dict[GpuRef, GpuState]
    stagger: dict[GpuRef, StaggerBlock]
    deps: DependencyResult
    candidates: dict[int, Candidate]
    placements: list[Placement]
    drained_for: dict[GpuRef, int] = field(default_factory=dict)
    drain_notes: dict[int, list[str]] = field(default_factory=dict)


def _summary(cand: Candidate) -> str:
    need = format_mib(cand.reserved_mib)
    if cand.n_gpus == 1:
        return f"needs {need} reserved on 1 GPU"
    return f"needs {need} reserved on each of {cand.n_gpus} GPUs (same host)"


def _gpu_reason(
    cand: Candidate,
    ref: GpuRef,
    ctx: ExplainContext,
    taken_by: dict[GpuRef, int],
) -> str | None:
    if ref in cand.static_reasons:
        return cand.static_reasons[ref]
    if cand.hard_block is not None:
        return "job not placeable (see notes)"
    drained = ctx.drained_for.get(ref)
    if drained is not None:
        return (
            "being drained for this job" if drained == cand.job_id else f"drained for job {drained}"
        )
    st = ctx.states[ref]
    if cand.reserved_mib > st.capacity_mib:
        return f"exceeds usable capacity ({format_mib(st.capacity_mib)})"
    if ref in ctx.stagger:
        return ctx.stagger[ref].reason
    if ref in taken_by:
        return f"job {taken_by[ref]} placed here this round"
    return None


def explain_job(cand: Candidate, ctx: ExplainContext) -> Explanation:
    inp = ctx.inp
    params = inp.params
    taken_by = {g: p.job_id for p in ctx.placements for g in p.gpus}
    shortfalls: list[GpuShortfall] = []
    fitting: list[GpuRef] = []
    for ref in sorted(ctx.states):
        reason = _gpu_reason(cand, ref, ctx, taken_by)
        free = ctx.states[ref].effective_free_mib
        if reason is None and free >= cand.reserved_mib:
            fitting.append(ref)
        shortfalls.append(GpuShortfall(ref, free, cand.reserved_mib, reason))

    notes: list[str] = []
    if cand.hard_block is not None:
        summary = cand.hard_block
        notes.append(cand.hard_block)
        return Explanation(cand.job_id, JobState.PENDING, summary, tuple(shortfalls), tuple(notes))

    summary = _summary(cand)
    if cand.n_gpus > 1:
        notes.append(f"needs {cand.n_gpus} distinct GPUs on the same host")
    pinned = ctx.deps.pinned_host.get(cand.job_id)
    if pinned is not None:
        notes.append(f"pinned to host '{pinned}' (--after-ok dependencies ran there)")
    if not cand.eligible:
        notes.append("no eligible GPU for this job (see per-GPU reasons)")
    stag = sorted(
        {ctx.stagger[g].job_id for g in cand.eligible if g in ctx.stagger},
    )
    if stag:
        notes.append("waiting for startup stagger to clear (job " + ", ".join(map(str, stag)) + ")")
    if fitting:
        names = ", ".join(str(g) for g in fitting)
        notes.append(f"fits on {names} but was not selected this round (higher-value placements)")

    if params.drain_enabled:
        extra = ctx.drain_notes.get(cand.job_id)
        if extra:
            notes.extend(extra)
        else:
            remaining = params.drain_after_s - cand.wait_s
            notes.append(
                f"drain starts after {format_duration(params.drain_after_s)} "
                f"(waited {format_duration(cand.wait_s)}"
                + (f", {format_duration(remaining)} to go)" if remaining > 0 else ")")
            )
    return Explanation(cand.job_id, JobState.PENDING, summary, tuple(shortfalls), tuple(notes))


def build_explanations(ctx: ExplainContext) -> dict[int, Explanation]:
    placed = {p.job_id for p in ctx.placements}
    out: dict[int, Explanation] = {}
    for job in sorted(ctx.inp.waiting_jobs, key=lambda j: j.id):
        if job.id in placed:
            continue
        change = ctx.deps.changed.get(job.id)
        if change is not None:
            if change.new_state == JobState.DEPENDENCY_FAILED:
                out[job.id] = Explanation(
                    job.id,
                    JobState.DEPENDENCY_FAILED,
                    f"dependency failed: {change.reason}",
                    notes=(change.reason,),
                )
            else:
                out[job.id] = Explanation(
                    job.id,
                    JobState.PENDING,
                    "dependencies satisfied; will be scheduled next round",
                    notes=(change.reason,),
                )
            continue
        blocked = ctx.deps.blocked.get(job.id)
        if blocked is not None:
            out[job.id] = Explanation(job.id, JobState.BLOCKED, blocked[0], notes=blocked[1])
            continue
        cand = ctx.candidates.get(job.id)
        if cand is not None:
            out[job.id] = explain_job(cand, ctx)
    return out
