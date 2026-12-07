"""Starvation drain and urgent jobs (PLAN §8.4, §8.4A).

A PENDING job is *starving* when ``now - pending_since >= drain_after_s``; an urgent job
is starving immediately. Starving jobs are handled before everything else, urgent ones
first (by submission order), then by longest wait:

* if the job fits now (capacity, no startup stagger, free slot) it is placed right away
  and its capacity is taken from the residual before the optimizer sees the rest;
* if it would fit once a startup stagger clears, nothing is drained (it goes first next
  round);
* otherwise GPUs are drained: new placements on them stop (except for this job) until
  running work frees enough space. Single GPU: the eligible GPU with the smallest
  shortfall (tie: host preference, then index). Multi-GPU: the N eligible GPUs of one
  host with the smallest total shortfall. A previous drain of the job is kept as long as
  it is still valid (stability). One GPU is drained for at most one job.

Running jobs are never touched (non-preemptive).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gpuq.contracts.models import Drain, DrainReason, GpuRef, Placement, SchedulerInput
from gpuq.contracts.units import format_duration, format_mib
from gpuq.scheduler.fallback import Residual, pick_gpus
from gpuq.scheduler.reservation import Candidate, GpuState
from gpuq.scheduler.stagger import StaggerBlock


@dataclass
class DrainOutcome:
    placements: list[Placement] = field(default_factory=list)
    drains: list[Drain] = field(default_factory=list)
    drained_for: dict[GpuRef, int] = field(default_factory=dict)
    notes: dict[int, list[str]] = field(default_factory=dict)
    handled: set[int] = field(default_factory=set)  # jobs fully dealt with here


def is_urgent(cand: Candidate) -> bool:
    return bool(cand.job.urgent or cand.job.spec.urgent)


def is_starving(cand: Candidate, inp: SchedulerInput) -> bool:
    if not inp.params.drain_enabled:
        return False
    return is_urgent(cand) or cand.wait_s >= inp.params.drain_after_s


def drain_order(cands: list[Candidate]) -> list[Candidate]:
    """Urgent first (submission order), then starving by longest wait."""
    return sorted(
        cands,
        key=lambda c: (
            (0, c.job.submitted_at, c.job_id) if is_urgent(c) else (1, -c.wait_s, c.job_id)
        ),
    )


def _label(cand: Candidate) -> str:
    if is_urgent(cand):
        return "urgent"
    return f"starving (waited {format_duration(cand.wait_s)})"


def plan_drains(
    inp: SchedulerInput,
    candidates: list[Candidate],
    states: dict[GpuRef, GpuState],
    stagger: dict[GpuRef, StaggerBlock],
    residual: Residual,
    host_rank: dict[str, int],
    preferred_hosts: frozenset[str] = frozenset(),
) -> DrainOutcome:
    """Place starving jobs that fit and choose drains for those that do not.

    ``residual`` is mutated: capacity and slots of GPUs taken by immediate placements
    are consumed.
    """
    out = DrainOutcome()
    if not inp.params.drain_enabled:
        return out
    previous = {d.job_id: d for d in inp.previous_drains}
    starving = drain_order([c for c in candidates if is_starving(c, inp)])
    taken_now: set[GpuRef] = set()
    stagger_refs = frozenset(stagger)

    for cand in starving:
        out.handled.add(cand.job_id)
        notes = out.notes.setdefault(cand.job_id, [])
        usable = [g for g in cand.eligible if g not in out.drained_for]

        chosen = pick_gpus(
            cand.n_gpus,
            cand.reserved_mib,
            usable,
            residual,
            host_rank,
            preferred_hosts,
            excluded=stagger_refs,
        )
        if chosen is not None:
            residual.take(chosen, cand.reserved_mib)
            taken_now.update(chosen)
            out.placements.append(Placement(cand.job_id, chosen, cand.reserved_mib))
            continue

        # Would it fit if the startup stagger had cleared?
        relaxed = Residual(
            free=dict(residual.free),
            slots={
                g: (1 if g in stagger_refs and g not in taken_now and states[g].ok else n)
                for g, n in residual.slots.items()
            },
        )
        later = pick_gpus(
            cand.n_gpus, cand.reserved_mib, usable, relaxed, host_rank, preferred_hosts
        )
        if later is not None:
            gpus = ", ".join(str(g) for g in later)
            notes.append(f"{_label(cand)}: fits on {gpus} once startup stagger clears; no drain")
            continue

        drainable = [
            g
            for g in usable
            if g not in taken_now and states[g].ok and states[g].capacity_mib >= cand.reserved_mib
        ]
        reason: DrainReason = "urgent" if is_urgent(cand) else "starvation"
        prev = previous.get(cand.job_id)
        gpus_chosen: tuple[GpuRef, ...] | None = None
        if (
            prev is not None
            and len(prev.gpus) == cand.n_gpus
            and len({g.host for g in prev.gpus}) == 1
            and all(g in drainable for g in prev.gpus)
        ):
            gpus_chosen = tuple(sorted(prev.gpus))  # stability: keep the previous drain
        else:
            gpus_chosen = _choose_drain(cand, drainable, residual, host_rank)
        if gpus_chosen is None:
            if cand.eligible:
                biggest = max(states[g].capacity_mib for g in cand.eligible)
                notes.append(
                    f"{_label(cand)}: no drain possible - needs {format_mib(cand.reserved_mib)} "
                    f"per GPU, largest usable capacity is {format_mib(biggest)}"
                )
            else:
                notes.append(f"{_label(cand)}: no drain possible - no eligible GPU")
            continue
        since = prev.since if prev is not None else inp.now
        out.drains.append(Drain(cand.job_id, gpus_chosen, reason, since))
        for g in gpus_chosen:
            out.drained_for[g] = cand.job_id
        names = ", ".join(str(g) for g in gpus_chosen)
        notes.append(f"{_label(cand)}: draining {names}")
    return out


def _choose_drain(
    cand: Candidate,
    drainable: list[GpuRef],
    residual: Residual,
    host_rank: dict[str, int],
) -> tuple[GpuRef, ...] | None:
    per_host: dict[str, list[tuple[int, int, GpuRef]]] = {}
    for g in drainable:
        shortfall = max(0, cand.reserved_mib - residual.free.get(g, 0))
        per_host.setdefault(g.host, []).append((shortfall, g.index, g))
    best: tuple[tuple, tuple[GpuRef, ...]] | None = None
    for host, entries in per_host.items():
        if len(entries) < cand.n_gpus:
            continue
        entries.sort()
        chosen = entries[: cand.n_gpus]
        key = (sum(e[0] for e in chosen), host_rank.get(host, len(host_rank)), host)
        if best is None or key < best[0]:
            best = (key, tuple(sorted(e[2] for e in chosen)))
    return best[1] if best else None
