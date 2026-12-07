from __future__ import annotations

import itertools
import random
import time

import pytest
from sim_helpers import (
    NOW,
    G,
    brute_force_best_primary,
    check_plan,
    random_input,
)

from gpuq.contracts.models import GpuRef, SchedulerParams
from gpuq.scheduler import optimizer
from gpuq.scheduler.engine import CpSatEngine
from gpuq.scheduler.fallback import solve_bfd
from gpuq.scheduler.optimizer import Item, Problem, Slot


def primary(inp, out) -> int:
    jobs = {j.id: j for j in inp.waiting_jobs}
    return sum(jobs[p.job_id].estimated_peak_mib * jobs[p.job_id].spec.gpus for p in out.placements)


# ------------------------------------------------------------------ brute force (engine)


@pytest.mark.parametrize("seed", range(60))
def test_engine_primary_matches_brute_force(seed):
    rng = random.Random(seed)
    inp = random_input(rng, n_jobs=rng.randint(1, 8), n_gpus=rng.randint(1, 3))
    out = CpSatEngine().plan(inp)
    check_plan(inp, out)
    assert primary(inp, out) == brute_force_best_primary(inp)
    assert out.solver in {"none", "cp_sat_optimal"}


# ------------------------------------------------------------------ brute force (optimizer)


def _brute_knapsack(problem: Problem) -> int:
    slots = sorted(problem.slots, key=lambda s: s.ref)
    items = list(problem.items)

    def rec(k, cap, jobs):
        if k == len(items):
            return 0
        best = rec(k + 1, cap, jobs)
        it = items[k]
        avail = [
            s.ref
            for s in slots
            if s.ref in it.eligible and cap[s.ref] >= it.reserved_mib and jobs[s.ref] > 0
        ]
        for host in {g.host for g in avail}:
            pool = [g for g in avail if g.host == host]
            for combo in itertools.combinations(pool, it.n_gpus):
                c2, j2 = dict(cap), dict(jobs)
                for g in combo:
                    c2[g] -= it.reserved_mib
                    j2[g] -= 1
                best = max(best, it.value + rec(k + 1, c2, j2))
        return best

    return rec(0, {s.ref: s.capacity_mib for s in slots}, {s.ref: s.max_jobs for s in slots})


@pytest.mark.parametrize("seed", range(60))
def test_optimizer_knapsack_matches_brute_force(seed):
    rng = random.Random(1000 + seed)
    refs = [GpuRef("a", 0), GpuRef("a", 1), GpuRef("b", 0)][: rng.randint(1, 3)]
    slots = tuple(
        Slot(r, rng.randint(20, 100) * G, max_jobs=rng.randint(1, 3), host_reward=rng.randint(0, 2))
        for r in refs
    )
    items = []
    for n in range(1, rng.randint(2, 8) + 1):
        ng = rng.choice([1, 1, 2, 3])
        res = rng.randint(5, 70) * G
        peak = res - rng.randint(0, 3) * G
        peak = max(G, peak)
        elig = frozenset(r for r in refs if rng.random() < 0.85)
        items.append(Item(n, ng, res, peak * ng, rng.randint(0, 50), elig))
    problem = Problem(slots, tuple(items))
    sol = optimizer.solve_cp_sat(problem, 5.0)
    assert sol is not None and sol.status == "optimal"
    assert optimizer.validate_assignments(problem, sol.assignments) == []
    assert optimizer.primary_value(problem, sol.assignments) == _brute_knapsack(problem)
    bfd = solve_bfd(problem)
    assert optimizer.validate_assignments(problem, bfd) == []
    assert optimizer.primary_value(problem, bfd) <= optimizer.primary_value(
        problem, sol.assignments
    )


# ------------------------------------------------------------------ large workloads


@pytest.mark.parametrize("seed,n_jobs", [(1, 100), (2, 150), (3, 200)])
def test_large_random_workload_valid_and_fast(seed, n_jobs):
    rng = random.Random(seed)
    timeout = 1.0
    params = SchedulerParams(drain_enabled=False, solver_timeout_s=timeout)
    inp = random_input(rng, n_jobs=n_jobs, n_gpus=3, params=params)
    t0 = time.perf_counter()
    out = CpSatEngine().plan(inp)
    elapsed = time.perf_counter() - t0
    check_plan(inp, out)
    assert elapsed < 2 * timeout + 0.5
    assert len(out.explanations) == n_jobs - len(out.placements)


def test_large_workload_with_drain_and_stagger_is_valid():
    rng = random.Random(7)
    inp = random_input(rng, n_jobs=150, n_gpus=3, params=SchedulerParams(solver_timeout_s=1.0))
    out = CpSatEngine().plan(inp)
    check_plan(inp, out)
    drained = [g for d in out.drains for g in d.gpus]
    assert len(drained) == len(set(drained))


def test_large_knapsack_many_jobs_per_gpu_within_time():
    rng = random.Random(11)
    refs = [GpuRef("a", 0), GpuRef("a", 1), GpuRef("b", 0)]
    slots = tuple(Slot(r, 180 * G, max_jobs=40) for r in refs)
    items = tuple(
        Item(
            n,
            1 + (n % 7 == 0),
            rng.randint(2, 30) * G,
            rng.randint(2, 30) * G,
            n % 40,
            frozenset(refs),
        )
        for n in range(1, 201)
    )
    problem = Problem(slots, items)
    t0 = time.perf_counter()
    sol = optimizer.solve_cp_sat(problem, 1.0)
    assert time.perf_counter() - t0 < 2.5
    assert sol is not None
    assert optimizer.validate_assignments(problem, sol.assignments) == []
    bfd = solve_bfd(problem)
    assert optimizer.primary_value(problem, sol.assignments) >= optimizer.primary_value(
        problem, bfd
    )


# ------------------------------------------------------------------ forced fallback


@pytest.mark.parametrize("mode", ["raise", "none", "timeout0"])
def test_forced_fallback_yields_valid_plan(monkeypatch, mode):
    rng = random.Random(5)
    inp = random_input(rng, n_jobs=120, n_gpus=3)
    if mode == "raise":

        def boom(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(optimizer, "solve_cp_sat", boom)
    elif mode == "none":
        monkeypatch.setattr(optimizer, "solve_cp_sat", lambda *a, **k: None)
    else:
        import dataclasses

        inp = dataclasses.replace(
            inp, params=SchedulerParams(drain_enabled=False, solver_timeout_s=0.0)
        )
    out = CpSatEngine().plan(inp)
    check_plan(inp, out)
    if mode != "timeout0":
        assert out.solver == "bfd"
    assert len(out.placements) >= 1


def test_fallback_plan_is_valid_bfd(monkeypatch):
    monkeypatch.setattr(optimizer, "solve_cp_sat", lambda *a, **k: None)
    rng = random.Random(9)
    inp = random_input(rng, n_jobs=30, n_gpus=3)
    out = CpSatEngine().plan(inp)
    assert out.solver == "bfd"
    check_plan(inp, out)


def test_determinism_on_random_instances():
    for seed in range(5):
        rng = random.Random(seed)
        inp = random_input(rng, n_jobs=60, n_gpus=3)
        assert CpSatEngine().plan(inp) == CpSatEngine().plan(inp)


def test_now_is_only_clock(monkeypatch):
    """The engine must not read the wall clock: freeze time.time to garbage."""
    rng = random.Random(3)
    inp = random_input(rng, n_jobs=20, n_gpus=3)
    expected = CpSatEngine().plan(inp)
    monkeypatch.setattr(time, "time", lambda: 123.0)
    assert CpSatEngine().plan(inp) == expected
    assert inp.now == NOW
