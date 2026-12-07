"""CP-SAT scheduling engine: ``CpSatEngine.plan(SchedulerInput) -> SchedulerOutput``.

Pipeline (pure, no IO, no clock reads; deterministic for identical input)::

    effective free per GPU (reservation.py)
    -> startup stagger blocks (stagger.py)
    -> dependency resolution (dependencies.py)
    -> starving / urgent jobs: place if they fit, else drain (drain.py)
    -> CP-SAT knapsack for the remaining jobs, BFD fallback (optimizer.py, fallback.py)
       (placement_policy == "local_first": two stages, preferred host first)
    -> final validation, explanations (explain.py)

Rules enforced here: only PENDING jobs are placed; at most ONE new job per GPU per round;
GPUs that are not ok, startup-blocked or drained for another job get no placements.
"""

from __future__ import annotations

from collections import defaultdict

from gpuq.contracts.models import (
    Placement,
    SchedulerInput,
    SchedulerOutput,
    SolverKind,
)
from gpuq.scheduler import optimizer
from gpuq.scheduler.dependencies import resolve_dependencies
from gpuq.scheduler.drain import plan_drains
from gpuq.scheduler.explain import ExplainContext, build_explanations
from gpuq.scheduler.fallback import Residual, solve_bfd
from gpuq.scheduler.optimizer import Item, Problem, Slot, wait_units
from gpuq.scheduler.reservation import Candidate, GpuState, build_candidate, compute_gpu_states
from gpuq.scheduler.stagger import blocked_gpus

_SOLVER_RANK: dict[str, int] = {"none": 0, "cp_sat_optimal": 1, "cp_sat_feasible": 2, "bfd": 3}


class CpSatEngine:
    """Implements ``gpuq.contracts.protocols.Engine``."""

    def plan(self, inp: SchedulerInput) -> SchedulerOutput:
        out = _plan(inp, force_bfd=False)
        if _validate_output(inp, out):
            out = _plan(inp, force_bfd=True)
            if _validate_output(inp, out):  # should be impossible; never emit a bad plan
                out = SchedulerOutput(
                    placements=(),
                    drains=out.drains,
                    state_changes=out.state_changes,
                    explanations=out.explanations,
                    solver="none",
                )
        return out


# --------------------------------------------------------------------------- internals


def _worst(kinds: list[SolverKind]) -> SolverKind:
    return max(kinds, key=lambda k: _SOLVER_RANK[k]) if kinds else "none"


def _solve_stage(
    problem: Problem,
    timeout_s: float,
    host_rank: dict[str, int],
    preferred: frozenset[str],
    force_bfd: bool,
) -> tuple[optimizer.Assignments, SolverKind]:
    bfd = solve_bfd(problem, host_rank, preferred)
    if optimizer.validate_assignments(problem, bfd):  # defensive: should never happen
        bfd = {}
    if force_bfd:
        return bfd, "bfd"
    try:
        sol = optimizer.solve_cp_sat(problem, timeout_s, hint=bfd)
    except Exception:
        sol = None
    if sol is None or optimizer.validate_assignments(problem, sol.assignments):
        return bfd, "bfd"
    if sol.status == "optimal":
        return sol.assignments, "cp_sat_optimal"
    # Feasible but unproven: never be worse than the greedy plan.
    if optimizer.primary_value(problem, bfd) > optimizer.primary_value(problem, sol.assignments):
        return bfd, "bfd"
    return sol.assignments, "cp_sat_feasible"


def _plan(inp: SchedulerInput, force_bfd: bool) -> SchedulerOutput:
    params = inp.params
    pref = params.host_preference
    host_rank = {h: i for i, h in enumerate(pref)}
    states = compute_gpu_states(inp)
    stagger = blocked_gpus(inp)
    deps = resolve_dependencies(inp)

    candidates: dict[int, Candidate] = {
        job.id: build_candidate(
            job, inp, states, deps.pinned_host.get(job.id), deps.hard_block.get(job.id)
        )
        for job in deps.placeable
    }
    residual = Residual(
        free={ref: st.effective_free_mib for ref, st in states.items()},
        slots={ref: 1 if (st.ok and ref not in stagger) else 0 for ref, st in states.items()},
    )
    local_first = params.placement_policy == "local_first" and bool(pref)
    preferred = frozenset(pref[:1]) if local_first else frozenset()

    # 1. starving / urgent jobs go first
    drain = plan_drains(
        inp, list(candidates.values()), states, stagger, residual, host_rank, preferred
    )
    placements: list[Placement] = list(drain.placements)

    # 2. optimizer for everything else
    rest = [c for _, c in sorted(candidates.items()) if c.job_id not in drain.handled]
    rest = [c for c in rest if c.eligible]
    kinds: list[SolverKind] = []
    stages: list[frozenset[str] | None] = [preferred, None] if preferred else [None]
    timeout = params.solver_timeout_s / len(stages)
    for stage_hosts in stages:
        if not rest:
            break
        slots = tuple(
            Slot(
                ref=ref,
                capacity_mib=residual.free[ref],
                max_jobs=residual.slots[ref],
                host_reward=max(0, len(pref) - host_rank.get(ref.host, len(pref))),
            )
            for ref in sorted(residual.free)
            if residual.slots[ref] > 0
            and ref not in drain.drained_for
            and (stage_hosts is None or ref.host in stage_hosts)
        )
        items = tuple(
            Item(
                job_id=c.job_id,
                n_gpus=c.n_gpus,
                reserved_mib=c.reserved_mib,
                value=c.value,
                wait_units=wait_units(c.wait_s),
                eligible=frozenset(c.eligible),
            )
            for c in rest
        )
        problem = Problem(slots=slots, items=items)
        if not slots:
            continue
        assignments, kind = _solve_stage(problem, timeout, host_rank, preferred, force_bfd)
        kinds.append(kind)
        by_id = {c.job_id: c for c in rest}
        for job_id, gpus in sorted(assignments.items()):
            cand = by_id[job_id]
            residual.take(gpus, cand.reserved_mib)
            placements.append(Placement(job_id, gpus, cand.reserved_mib))
        rest = [c for c in rest if c.job_id not in assignments]

    placements.sort(key=lambda p: p.job_id)
    explanations = build_explanations(
        ExplainContext(
            inp=inp,
            states=states,
            stagger=stagger,
            deps=deps,
            candidates=candidates,
            placements=placements,
            drained_for=drain.drained_for,
            drain_notes=drain.notes,
        )
    )
    return SchedulerOutput(
        placements=tuple(placements),
        drains=tuple(drain.drains),
        state_changes=deps.state_changes,
        explanations=explanations,
        solver=_worst(kinds),
    )


def _validate_output(inp: SchedulerInput, out: SchedulerOutput) -> list[str]:
    """Independent check of the final plan against the raw input."""
    errors: list[str] = []
    states: dict = compute_gpu_states(inp)
    stagger = blocked_gpus(inp)
    deps = resolve_dependencies(inp)
    jobs = {j.id: j for j in deps.placeable}
    drained_for = {g: d.job_id for d in out.drains for g in d.gpus}
    drain_gpu_owner_ok = len(drained_for) == sum(len(d.gpus) for d in out.drains)
    if not drain_gpu_owner_ok:
        errors.append("a GPU is drained for more than one job")
    used_mib: dict = defaultdict(int)
    used_n: dict = defaultdict(int)
    seen: set[int] = set()
    for p in out.placements:
        job = jobs.get(p.job_id)
        if job is None:
            errors.append(f"job {p.job_id}: not a placeable PENDING job")
            continue
        if p.job_id in seen:
            errors.append(f"job {p.job_id}: placed twice")
        seen.add(p.job_id)
        cand = build_candidate(
            job, inp, states, deps.pinned_host.get(job.id), deps.hard_block.get(job.id)
        )
        if p.reserved_mib_per_gpu != job.reserved_mib_per_gpu:
            errors.append(f"job {p.job_id}: wrong reservation size")
        if len(p.gpus) != cand.n_gpus or len(set(p.gpus)) != len(p.gpus):
            errors.append(f"job {p.job_id}: wrong GPU count")
        if len({g.host for g in p.gpus}) > 1:
            errors.append(f"job {p.job_id}: GPUs on several hosts")
        for g in p.gpus:
            if g not in cand.eligible:
                errors.append(f"job {p.job_id}: GPU {g} not eligible")
            if g in stagger:
                errors.append(f"job {p.job_id}: GPU {g} in startup stagger")
            if drained_for.get(g, p.job_id) != p.job_id:
                errors.append(f"job {p.job_id}: GPU {g} drained for job {drained_for[g]}")
            used_mib[g] += p.reserved_mib_per_gpu
            used_n[g] += 1
    for g, mib in used_mib.items():
        st: GpuState | None = states.get(g)
        if st is None or mib > st.effective_free_mib:
            errors.append(f"GPU {g}: over capacity")
        if used_n[g] > 1:
            errors.append(f"GPU {g}: more than one new job in a round")
    return errors
