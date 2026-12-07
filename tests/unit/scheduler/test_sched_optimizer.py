from __future__ import annotations

from sched_helpers import G

from gpuq.contracts.models import GpuRef
from gpuq.scheduler import optimizer
from gpuq.scheduler.fallback import Residual, pick_gpus, solve_bfd
from gpuq.scheduler.optimizer import Item, Problem, Slot

A1, A2, B1 = GpuRef("a", 1), GpuRef("a", 2), GpuRef("b", 1)


def item(job_id, n=1, res=10, value=None, wait=0, eligible=(A1, A2, B1)):
    return Item(
        job_id, n, res * G, (value if value is not None else res) * G * n, wait, frozenset(eligible)
    )


def problem(slots, items):
    return Problem(tuple(slots), tuple(items))


def test_validate_catches_violations():
    p = problem(
        [Slot(A1, 10 * G, 1), Slot(A2, 10 * G, 1), Slot(B1, 10 * G, 1)], [item(1, n=2, res=8)]
    )
    v = optimizer.validate_assignments
    assert v(p, {1: (A1, A2)}) == []
    assert v(p, {1: (A1, B1)})  # two hosts
    assert v(p, {1: (A1,)})  # wrong count
    assert v(p, {1: (A1, A1)})  # duplicate
    assert v(p, {2: (A1,)})  # unknown job
    p2 = problem([Slot(A1, 10 * G, 1)], [item(1, res=8), item(2, res=8)])
    assert v(p2, {1: (A1,), 2: (A1,)})  # capacity and slots
    p3 = problem([Slot(A1, 10 * G, 1)], [item(1, res=8, eligible=(A2,))])
    assert v(p3, {1: (A1,)})  # not eligible


def test_knapsack_multiple_jobs_per_gpu():
    p = problem([Slot(A1, 100 * G, 5)], [item(1, res=60), item(2, res=40), item(3, res=45)])
    sol = optimizer.solve_cp_sat(p, 1.0)
    assert sol.status == "optimal"
    assert set(sol.assignments) == {1, 2}  # 100 exactly beats 60+45 > 100
    assert optimizer.validate_assignments(p, sol.assignments) == []


def test_multi_gpu_same_host_in_solver():
    p = problem(
        [Slot(A1, 10 * G), Slot(B1, 10 * G), Slot(A2, 10 * G)],
        [item(1, n=2, res=10)],
    )
    sol = optimizer.solve_cp_sat(p, 1.0)
    assert sol.assignments == {1: (A1, A2)}


def test_unplaceable_items_pruned():
    p = problem([Slot(A1, 10 * G)], [item(1, res=50), item(2, n=2, res=5)])
    sol = optimizer.solve_cp_sat(p, 1.0)
    assert sol.assignments == {}


def test_wait_term_breaks_ties():
    p = problem([Slot(A1, 10 * G, 1)], [item(1, res=10, wait=1), item(2, res=10, wait=9)])
    assert set(optimizer.solve_cp_sat(p, 1.0).assignments) == {2}


def test_host_reward_breaks_ties():
    p = problem(
        [Slot(A1, 10 * G, 1, host_reward=0), Slot(B1, 10 * G, 1, host_reward=2)],
        [item(1, res=10)],
    )
    assert optimizer.solve_cp_sat(p, 1.0).assignments == {1: (B1,)}


def test_wait_cap_and_units():
    assert optimizer.wait_units(0) == 0
    assert optimizer.wait_units(-5) == 0
    assert optimizer.wait_units(1800) == 1
    assert optimizer.wait_units(10**9) == optimizer.WAIT_CAP


def test_deterministic():
    p = problem(
        [Slot(A1, 90 * G), Slot(A2, 80 * G), Slot(B1, 70 * G)],
        [item(n, res=5 + 7 * n % 60, wait=n) for n in range(1, 15)],
    )
    runs = [optimizer.solve_cp_sat(p, 1.0).assignments for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


# ------------------------------------------------------------------ fallback


def test_bfd_decreasing_order_and_best_fit():
    p = problem(
        [Slot(A1, 100 * G), Slot(A2, 50 * G)],
        [item(1, res=10), item(2, res=45)],
    )
    out = solve_bfd(p)
    assert out == {2: (A2,), 1: (A1,)}  # big job takes the tight GPU first
    assert optimizer.validate_assignments(p, out) == []


def test_bfd_multi_gpu_prefers_tightest_host():
    p = problem(
        [Slot(A1, 100 * G), Slot(A2, 100 * G), Slot(B1, 60 * G), Slot(GpuRef("b", 2), 60 * G)],
        [item(1, n=2, res=50, eligible=(A1, A2, B1, GpuRef("b", 2)))],
    )
    assert solve_bfd(p) == {1: (B1, GpuRef("b", 2))}


def test_bfd_skips_unfittable():
    p = problem([Slot(A1, 10 * G)], [item(1, res=20), item(2, res=5)])
    assert solve_bfd(p) == {2: (A1,)}


def test_bfd_preferred_hosts_first():
    p = problem([Slot(A1, 100 * G), Slot(B1, 20 * G)], [item(1, res=10)])
    assert solve_bfd(p) == {1: (B1,)}  # tightest
    assert solve_bfd(p, {"a": 0}, frozenset({"a"})) == {1: (A1,)}


def test_pick_gpus_respects_slots_and_exclusions():
    r = Residual(free={A1: 50 * G, A2: 50 * G}, slots={A1: 0, A2: 1})
    assert pick_gpus(1, 10 * G, [A1, A2], r, {}) == (A2,)
    assert pick_gpus(1, 10 * G, [A1, A2], r, {}, excluded=frozenset({A2})) is None
    assert pick_gpus(2, 10 * G, [A1, A2], r, {}) is None
    r.take((A2,), 10 * G)
    assert pick_gpus(1, 10 * G, [A2], r, {}) is None
