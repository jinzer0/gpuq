"""CP-SAT placement model (PLAN §8.1-8.3): a multiple knapsack.

Problem
    * ``Slot``: a GPU that can take new work this round, with its remaining capacity (MiB)
      and the number of additional jobs it may still receive (``max_jobs``; the engine
      uses 1 = "one new job per GPU per round").
    * ``Item``: a job needing ``n_gpus`` distinct GPUs of ONE host, each with
      ``reserved_mib`` free, chosen among ``eligible`` GPUs.

Objective (single weighted sum, maximised)
    Terms, from most to least important (all non-negative "rewards"):

    0. primary   Σ estimated_peak_mib × gpus of selected jobs (NOT the reservation)
    1. wait      Σ min(WAIT_CAP, wait_s // WAIT_UNIT_S) of selected jobs
    2. count     number of selected jobs
    3. packing   fragmentation proxy, see below
    4. host      host preference: Σ over used GPUs of ``slot.host_reward``
                 (= len(host_preference) - rank, 0 for unlisted hosts)

    Weights are chosen so that the *largest possible total* of all lower terms is smaller
    than one unit of the next higher term; the secondary terms therefore only break ties
    of the higher ones (lexicographic order) and can never override the primary term,
    whose granularity is 1 MiB. Bounds use the real maximum number of selected pairs
    (``Σ max_jobs``), which is tiny (about the number of GPUs). If the weights would
    overflow a safe int64 range the lowest terms are dropped until they fit.

Fragmentation proxy ("tight fit")
    For every selected (job, gpu) pair the reward is ``floor(Q × reserved / capacity_gpu)``,
    i.e. the share of the GPU's currently free space the job fills (Q = 20 levels).
    Maximising it prefers placing a job on the GPU where it fits most tightly, which keeps
    the larger free regions of the other GPUs contiguous for bigger jobs later.

Determinism: one search worker, fixed seed, items/GPUs sorted, BFD solution as hint.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from ortools.sat.python import cp_model

from gpuq.contracts.models import GpuRef

WAIT_UNIT_S = 1800.0  # wait term granularity: 30 minutes
WAIT_CAP = 200  # ... saturating at ~4 days
FRAG_LEVELS = 20  # Q
_SAFE_OBJECTIVE_LIMIT = 2**59


@dataclass(frozen=True)
class Slot:
    ref: GpuRef
    capacity_mib: int
    max_jobs: int = 1
    host_reward: int = 0


@dataclass(frozen=True)
class Item:
    job_id: int
    n_gpus: int
    reserved_mib: int
    value: int  # estimated_peak_mib * n_gpus
    wait_units: int
    eligible: frozenset[GpuRef]


@dataclass(frozen=True)
class Problem:
    slots: tuple[Slot, ...]
    items: tuple[Item, ...]


Assignments = dict[int, tuple[GpuRef, ...]]


@dataclass(frozen=True)
class Solution:
    assignments: Assignments
    status: Literal["optimal", "feasible"]


def primary_value(problem: Problem, assignments: Assignments) -> int:
    by_id = {it.job_id: it for it in problem.items}
    return sum(by_id[j].value for j in assignments)


def wait_units(wait_s: float) -> int:
    return int(min(WAIT_CAP, max(0.0, wait_s) // WAIT_UNIT_S))


def validate_assignments(problem: Problem, assignments: Assignments) -> list[str]:
    """Return a list of violations (empty = valid)."""
    errors: list[str] = []
    slots = {s.ref: s for s in problem.slots}
    items = {it.job_id: it for it in problem.items}
    used_mib: dict[GpuRef, int] = defaultdict(int)
    used_jobs: dict[GpuRef, int] = defaultdict(int)
    for job_id, gpus in assignments.items():
        item = items.get(job_id)
        if item is None:
            errors.append(f"job {job_id}: unknown item")
            continue
        if len(gpus) != item.n_gpus or len(set(gpus)) != len(gpus):
            errors.append(f"job {job_id}: needs {item.n_gpus} distinct GPUs, got {list(gpus)}")
        if len({g.host for g in gpus}) > 1:
            errors.append(f"job {job_id}: GPUs span several hosts")
        for g in gpus:
            if g not in slots:
                errors.append(f"job {job_id}: GPU {g} not available")
            if g not in item.eligible:
                errors.append(f"job {job_id}: GPU {g} not eligible")
            used_mib[g] += item.reserved_mib
            used_jobs[g] += 1
    for g, mib in used_mib.items():
        slot = slots.get(g)
        if slot is None:
            continue
        if mib > slot.capacity_mib:
            errors.append(f"GPU {g}: {mib} MiB reserved > capacity {slot.capacity_mib}")
        if used_jobs[g] > slot.max_jobs:
            errors.append(f"GPU {g}: {used_jobs[g]} jobs > limit {slot.max_jobs}")
    return errors


def _feasible_pairs(problem: Problem) -> dict[int, list[Slot]]:
    """Per item: slots it may use (eligible and large enough), only if at least
    ``n_gpus`` of them share a host."""
    out: dict[int, list[Slot]] = {}
    for item in problem.items:
        cand = [
            s
            for s in problem.slots
            if s.ref in item.eligible and s.max_jobs > 0 and item.reserved_mib <= s.capacity_mib
        ]
        per_host: dict[str, int] = defaultdict(int)
        for s in cand:
            per_host[s.ref.host] += 1
        if any(c >= item.n_gpus for c in per_host.values()):
            out[item.job_id] = [s for s in cand if per_host[s.ref.host] >= item.n_gpus]
    return out


def solve_cp_sat(
    problem: Problem,
    time_limit_s: float,
    hint: Assignments | None = None,
) -> Solution | None:
    """Solve the knapsack. Returns ``None`` when CP-SAT yields no usable solution."""
    feasible = _feasible_pairs(problem)
    items = sorted((it for it in problem.items if it.job_id in feasible), key=lambda i: i.job_id)
    if not items:
        return Solution({}, "optimal")
    slots = sorted(problem.slots, key=lambda s: s.ref)
    slot_by_ref = {s.ref: s for s in slots}

    model = cp_model.CpModel()
    y = {it.job_id: model.NewBoolVar(f"y{it.job_id}") for it in items}
    x: dict[tuple[int, GpuRef], cp_model.IntVar] = {}
    for it in items:
        for s in feasible[it.job_id]:
            x[it.job_id, s.ref] = model.NewBoolVar(f"x{it.job_id}_{s.ref}")

    for it in items:
        refs = [s.ref for s in feasible[it.job_id]]
        model.Add(sum(x[it.job_id, r] for r in refs) == it.n_gpus * y[it.job_id])
        hosts = sorted({r.host for r in refs})
        if it.n_gpus > 1 and len(hosts) > 1:  # all chosen GPUs on one host
            z = {h: model.NewBoolVar(f"z{it.job_id}_{h}") for h in hosts}
            model.Add(sum(z.values()) == y[it.job_id])
            for r in refs:
                model.Add(x[it.job_id, r] <= z[r.host])

    for s in slots:
        on_gpu = [(it, x[it.job_id, s.ref]) for it in items if (it.job_id, s.ref) in x]
        if not on_gpu:
            continue
        model.Add(sum(it.reserved_mib * v for it, v in on_gpu) <= s.capacity_mib)
        model.Add(sum(v for _, v in on_gpu) <= s.max_jobs)

    # ---- objective ------------------------------------------------------------------
    pair_cap = min(len(x), sum(s.max_jobs for s in slots))
    jobs_max = min(len(items), pair_cap)
    n_slots_used = len({r for (_, r) in x})
    host_bound = pair_cap * max([s.host_reward for s in slots] + [0])
    frag_bound = n_slots_used * FRAG_LEVELS
    total_value = sum(it.value for it in items)

    def weights(use_host: bool, use_frag: bool, use_count: bool, use_wait: bool):
        lower = 0
        w_host = w_frag = w_count = w_wait = 0
        if use_host:
            w_host = 1
            lower += host_bound * w_host
        if use_frag:
            w_frag = lower + 1
            lower += frag_bound * w_frag
        if use_count:
            w_count = lower + 1
            lower += jobs_max * w_count
        if use_wait:
            w_wait = lower + 1
            lower += jobs_max * WAIT_CAP * w_wait
        return w_host, w_frag, w_count, w_wait, lower + 1, lower

    flags = [True, True, True, True]
    while True:
        w_host, w_frag, w_count, w_wait, w_primary, lower = weights(*flags)
        if w_primary * total_value + lower <= _SAFE_OBJECTIVE_LIMIT or not any(flags):
            break
        flags[next(i for i, f in enumerate(flags) if f)] = False  # drop the lowest term

    objective = []
    for it in items:
        objective.append((w_primary * it.value + w_wait * it.wait_units + w_count) * y[it.job_id])
        for s in feasible[it.job_id]:
            slot = slot_by_ref[s.ref]
            frag = it.reserved_mib * FRAG_LEVELS // max(1, slot.capacity_mib)
            objective.append((w_frag * frag + w_host * slot.host_reward) * x[it.job_id, s.ref])
    model.Maximize(sum(objective))

    if hint:
        for it in items:
            chosen = set(hint.get(it.job_id, ()))
            model.AddHint(y[it.job_id], 1 if chosen else 0)
            for s in feasible[it.job_id]:
                model.AddHint(x[it.job_id, s.ref], 1 if s.ref in chosen else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(time_limit_s, 0.001)
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 0
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    assignments: Assignments = {}
    for it in items:
        if solver.Value(y[it.job_id]):
            assignments[it.job_id] = tuple(
                sorted(s.ref for s in feasible[it.job_id] if solver.Value(x[it.job_id, s.ref]))
            )
    return Solution(assignments, "optimal" if status == cp_model.OPTIMAL else "feasible")
