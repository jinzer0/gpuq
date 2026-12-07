from __future__ import annotations

import dataclasses

import pytest
from sched_helpers import G, check_plan, gpu, inp, job, params, placed

from gpuq.contracts.models import GpuRef, Reservation
from gpuq.scheduler import optimizer
from gpuq.scheduler.engine import CpSatEngine

L1 = GpuRef("local", 1)


def plan(i):
    out = CpSatEngine().plan(i)
    check_plan(i, out)
    return out


def test_engine_satisfies_protocol():
    from gpuq.contracts.protocols import Engine

    assert isinstance(CpSatEngine(), Engine)


def test_empty_input():
    out = plan(inp([gpu()]))
    assert out.placements == () and out.drains == () and out.solver == "none"


def test_simple_placement_reports_solver():
    out = plan(inp([gpu()], [job(1, 10)]))
    assert placed(out) == {1: ("local:1",)}
    assert out.solver == "cp_sat_optimal"
    assert out.placements[0].reserved_mib_per_gpu == 10 * G


def test_reservation_size_is_authoritative():
    j = dataclasses.replace(job(1, 10, margin=0.1), reserved_mib_per_gpu=20 * G)
    out = plan(inp([gpu(free_g=15)], [j]))
    assert out.placements == ()  # 15G free < 20G authoritative reservation
    out = plan(inp([gpu(free_g=25)], [j]))
    assert out.placements[0].reserved_mib_per_gpu == 20 * G


def test_unused_reservation_blocks_placement():
    i = inp(
        [gpu(free_g=100)],
        [job(1, 60)],
        reservations=[Reservation(9, L1, 50 * G, current_mib=0)],
    )
    assert plan(i).placements == ()  # effective free is 50G


def test_no_double_subtraction_allows_placement():
    i = inp(
        [gpu(free_g=100)],
        [job(1, 60)],
        reservations=[Reservation(9, L1, 50 * G, current_mib=50 * G)],  # fully used already
    )
    assert placed(plan(i)) == {1: ("local:1",)}


def test_attribution_unreliable_is_conservative():
    i = inp(
        [gpu(free_g=100)],
        [job(1, 60)],
        reservations=[Reservation(9, L1, 50 * G, current_mib=50 * G, attribution_reliable=False)],
    )
    assert plan(i).placements == ()


def test_failed_gpu_gets_no_placement():
    out = plan(inp([gpu(index=1, ok=False), gpu(index=2)], [job(1, 10)]))
    assert placed(out) == {1: ("local:2",)}
    out = plan(inp([gpu(index=1, ok=False)], [job(1, 10)]))
    assert out.placements == ()
    assert out.explanations[1].gpus[0].reason == "gpu query failed"


def test_safety_buffer_applied():
    i = inp([gpu(free_g=100)], [job(1, 90)], safety={"local": 20 * G})
    assert plan(i).placements == ()


def test_project_host_rules():
    gpus = [gpu("local", 1, free_g=10), gpu("rtx", 0)]
    big = job(1, 50)
    assert plan(inp(gpus, [big], project_hosts={"proj": frozenset({"local"})})).placements == ()
    out = plan(inp(gpus, [big], project_hosts={"proj": frozenset({"local", "rtx"})}))
    assert placed(out) == {1: ("rtx:0",)}
    # project unknown -> local only
    assert plan(inp(gpus, [big], project_hosts={})).placements == ()
    assert plan(inp(gpus, [job(2, 5)], project_hosts={})).placements[0].gpus[0].host == "local"


def test_host_pin():
    gpus = [gpu("local", 1), gpu("rtx", 0)]
    ph = {"proj": frozenset({"local", "rtx"})}
    out = plan(inp(gpus, [job(1, 10, host="rtx")], project_hosts=ph))
    assert placed(out) == {1: ("rtx:0",)}
    out = plan(inp(gpus, [job(1, 10, host="rtx")], project_hosts={"proj": frozenset({"local"})}))
    assert out.placements == ()
    reasons = {s.gpu.host: s.reason for s in out.explanations[1].gpus}
    assert reasons["rtx"] == "host 'rtx' not enabled for project 'proj'"
    assert reasons["local"] == "pinned to host rtx"


def test_multi_gpu_needs_same_host():
    gpus = [gpu("local", 1), gpu("rtx", 0)]
    ph = {"proj": frozenset({"local", "rtx"})}
    two = job(1, 10, gpus=2)
    out = plan(inp(gpus, [two], project_hosts=ph))
    assert out.placements == ()  # one GPU on each of two hosts is not enough
    gpus = [gpu("local", 1), gpu("local", 2), gpu("rtx", 0)]
    out = plan(inp(gpus, [two], project_hosts=ph))
    assert placed(out) == {1: ("local:1", "local:2")}


def test_multi_gpu_requires_capacity_on_every_gpu():
    gpus = [gpu("local", 1, free_g=100), gpu("local", 2, free_g=20)]
    assert plan(inp(gpus, [job(1, 50, gpus=2)])).placements == ()


def test_multi_gpu_split_host_choice_with_capacity():
    gpus = [
        gpu("local", 1, free_g=20),
        gpu("local", 2, free_g=100),
        gpu("rtx", 0, free_g=100),
        gpu("rtx", 1, free_g=100),
    ]
    ph = {"proj": frozenset({"local", "rtx"})}
    out = plan(inp(gpus, [job(1, 50, gpus=2)], project_hosts=ph))
    assert placed(out) == {1: ("rtx:0", "rtx:1")}


def test_backfill_big_head_of_queue_does_not_block_small_jobs():
    gpus = [gpu(index=1, free_g=40), gpu(index=2, free_g=30)]
    jobs = [job(1, 150, waited_s=100), job(2, 20, waited_s=50), job(3, 25)]
    out = plan(inp(gpus, jobs))
    assert set(placed(out)) == {2, 3}
    assert 1 in out.explanations


def test_primary_objective_is_peak_not_reservation():
    # One GPU, 80G free. A: peak 50 / reserved 75 (huge margin). B: peak 60 / reserved 66.
    a = job(1, 50, margin=0.5)
    b = job(2, 60, margin=0.1)
    out = plan(inp([gpu(free_g=80)], [a, b]))
    assert placed(out) == {2: ("local:1",)}


def test_prefers_larger_total_peak():
    jobs = [job(1, 100), job(2, 60), job(3, 60)]
    out = plan(inp([gpu(index=1, free_g=100), gpu(index=2, free_g=100)], jobs))
    assert len(out.placements) == 2
    assert 1 in placed(out)


def test_tiebreak_longer_wait_wins():
    out = plan(inp([gpu(free_g=50)], [job(1, 40, waited_s=100), job(2, 40, waited_s=5000)]))
    assert set(placed(out)) == {2}


def test_tiebreak_more_jobs_wins():
    # Same total peak: one 60 job vs two 30 jobs; only one GPU slot per round would
    # hide this, so test the optimizer layer with room for two jobs on the GPU.
    slot = optimizer.Slot(GpuRef("local", 1), capacity_mib=60 * G, max_jobs=3)
    el = frozenset({slot.ref})
    items = (
        optimizer.Item(1, 1, 60 * G, 60 * G, 0, el),
        optimizer.Item(2, 1, 30 * G, 30 * G, 0, el),
        optimizer.Item(3, 1, 30 * G, 30 * G, 0, el),
    )
    sol = optimizer.solve_cp_sat(optimizer.Problem((slot,), items), 1.0)
    assert set(sol.assignments) == {2, 3}


def test_tiebreak_tight_fit_preserves_large_free_region():
    gpus = [gpu(index=1, free_g=100), gpu(index=2, free_g=50)]
    out = plan(inp(gpus, [job(1, 40)]))
    assert placed(out) == {1: ("local:2",)}  # tighter fit, keeps the 100G GPU whole


def test_tiebreak_host_preference_when_equal():
    gpus = [gpu("rtx", 0), gpu("local", 1)]
    ph = {"proj": frozenset({"local", "rtx"})}
    out = plan(inp(gpus, [job(1, 40)], project_hosts=ph, params=params(host_preference=("local",))))
    assert placed(out) == {1: ("local:1",)}
    out = plan(inp(gpus, [job(1, 40)], project_hosts=ph, params=params(host_preference=("rtx",))))
    assert placed(out) == {1: ("rtx:0",)}


def test_secondary_terms_never_override_primary():
    # Long-waiting small job vs fresh big job competing for the single GPU.
    out = plan(
        inp(
            [gpu(free_g=100)],
            [job(1, 10, waited_s=10**7), job(2, 90)],
            params=params(drain_enabled=False),
        )
    )
    assert set(placed(out)) == {2}


def test_local_first_vs_unified_pool():
    gpus = [gpu("local", 1, free_g=100), gpu("rtx", 0, free_g=50)]
    ph = {"proj": frozenset({"local", "rtx"})}
    jobs = [job(1, 40)]
    unified = plan(
        inp(gpus, jobs, project_hosts=ph, params=params(placement_policy="unified_pool"))
    )
    assert placed(unified) == {1: ("rtx:0",)}  # tightest fit across the pool
    local = plan(inp(gpus, jobs, project_hosts=ph, params=params(placement_policy="local_first")))
    assert placed(local) == {1: ("local:1",)}


def test_local_first_overflows_to_remote():
    gpus = [gpu("local", 1, free_g=100), gpu("rtx", 0, free_g=100)]
    ph = {"proj": frozenset({"local", "rtx"})}
    jobs = [job(1, 90), job(2, 80)]
    out = plan(inp(gpus, jobs, project_hosts=ph, params=params(placement_policy="local_first")))
    assert placed(out) == {1: ("local:1",), 2: ("rtx:0",)}


def test_local_first_does_not_use_remote_if_local_suffices():
    gpus = [gpu("local", 1, free_g=100), gpu("local", 2, free_g=100), gpu("rtx", 0, free_g=100)]
    ph = {"proj": frozenset({"local", "rtx"})}
    out = plan(
        inp(
            gpus,
            [job(1, 90), job(2, 80)],
            project_hosts=ph,
            params=params(placement_policy="local_first"),
        )
    )
    assert all(g.startswith("local") for gs in placed(out).values() for g in gs)


def test_determinism_same_input_same_output():
    gpus = [gpu("local", 1, free_g=90), gpu("local", 2, free_g=120), gpu("rtx", 0, free_g=60)]
    ph = {"proj": frozenset({"local", "rtx"})}
    jobs = [job(n, 5 + (n * 7) % 50, waited_s=n * 10, gpus=1 + (n % 4 == 0)) for n in range(1, 40)]
    i = inp(gpus, jobs, project_hosts=ph)
    outs = [CpSatEngine().plan(i) for _ in range(3)]
    assert outs[0] == outs[1] == outs[2]


def test_cp_sat_failure_falls_back_to_bfd(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("solver exploded")

    monkeypatch.setattr(optimizer, "solve_cp_sat", boom)
    i = inp([gpu(index=1), gpu(index=2)], [job(1, 10), job(2, 20), job(3, 30)])
    out = plan(i)
    assert out.solver == "bfd"
    assert set(placed(out)) == {2, 3}  # BFD takes the biggest first


def test_cp_sat_no_solution_falls_back(monkeypatch):
    monkeypatch.setattr(optimizer, "solve_cp_sat", lambda *a, **k: None)
    out = plan(inp([gpu()], [job(1, 10)]))
    assert out.solver == "bfd" and set(placed(out)) == {1}


def test_invalid_cp_sat_result_is_rejected(monkeypatch):
    def bad(problem, timeout, hint=None):
        # claims every job on one GPU (over capacity / over slot limit)
        slot = problem.slots[0].ref
        return optimizer.Solution({it.job_id: (slot,) for it in problem.items}, "optimal")

    monkeypatch.setattr(optimizer, "solve_cp_sat", bad)
    i = inp([gpu(free_g=30)], [job(1, 20), job(2, 20)])
    out = plan(i)
    assert out.solver == "bfd" and len(out.placements) == 1


def test_zero_timeout_still_valid_plan():
    i = inp(
        [gpu(index=1), gpu(index=2)],
        [job(n, 10 * n) for n in range(1, 6)],
        params=params(solver_timeout_s=0.0),
    )
    out = plan(i)
    assert out.solver in {"bfd", "cp_sat_feasible", "cp_sat_optimal"}
    assert len(out.placements) == 2


def test_only_pending_jobs_placed():
    from gpuq.contracts.models import JobState

    running_like = job(1, 10, state=JobState.RUNNING)
    out = plan(inp([gpu()], [running_like, job(2, 10)]))
    assert set(placed(out)) == {2}


@pytest.mark.parametrize("n_jobs", [0, 1, 7])
def test_output_is_sorted_by_job_id(n_jobs):
    gpus = [gpu(index=k) for k in range(1, 9)]
    out = plan(inp(gpus, [job(n, 5) for n in reversed(range(1, n_jobs + 1))]))
    ids = [p.job_id for p in out.placements]
    assert ids == sorted(ids)
