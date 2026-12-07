from __future__ import annotations

import dataclasses

from sched_helpers import NOW, G, check_plan, gpu, inp, job, params, placed

from gpuq.contracts.models import Drain, GpuRef, Reservation, StartupInfo
from gpuq.scheduler.engine import CpSatEngine

L1 = GpuRef("local", 1)
L2 = GpuRef("local", 2)
H6 = 6 * 3600


def plan(i):
    out = CpSatEngine().plan(i)
    check_plan(i, out)
    return out


def busy(ref: GpuRef, job_id: int, reserved_g: float, current_g: float = 0.0):
    return Reservation(job_id, ref, int(reserved_g * G), int(current_g * G))


def two_busy_gpus(**kw):
    """local:1 has 30G effective free, local:2 has 60G; a 100G job cannot fit anywhere."""
    gpus = [gpu(index=1, free_g=30), gpu(index=2, free_g=60)]
    return gpus


def test_no_drain_before_threshold():
    i = inp(two_busy_gpus(), [job(1, 100, waited_s=H6 - 1)])
    out = plan(i)
    assert out.drains == ()
    assert any("drain starts after 6h" in n for n in out.explanations[1].notes)


def test_drain_at_threshold_picks_smallest_shortfall():
    i = inp(two_busy_gpus(), [job(1, 100, waited_s=H6)])
    out = plan(i)
    (d,) = out.drains
    assert d.job_id == 1 and d.gpus == (L2,) and d.reason == "starvation" and d.since == NOW
    assert any("draining local:2" in n for n in out.explanations[1].notes)


def test_drained_gpu_accepts_no_new_placements():
    gpus = two_busy_gpus()
    i = inp(gpus, [job(1, 100, waited_s=H6), job(2, 10), job(3, 10)])
    out = plan(i)
    assert out.drains[0].gpus == (L2,)
    (p,) = out.placements  # both small jobs would fit on local:2, which is drained
    assert p.gpus == (L1,)
    (waiting,) = {2, 3} - {p.job_id}
    reasons = {s.gpu: s.reason for s in out.explanations[waiting].gpus}
    assert reasons[L2] == "drained for job 1"


def test_drain_disabled():
    i = inp(
        two_busy_gpus(),
        [job(1, 100, waited_s=H6 * 10), job(2, 10)],
        params=params(drain_enabled=False),
    )
    out = plan(i)
    assert out.drains == ()
    assert placed(out) == {2: ("local:2",)} or placed(out) == {2: ("local:1",)}


def test_urgent_drains_immediately():
    i = inp(two_busy_gpus(), [job(1, 100, urgent=True)])
    out = plan(i)
    (d,) = out.drains
    assert d.reason == "urgent" and d.gpus == (L2,)
    assert any(n.startswith("urgent: draining local:2") for n in out.explanations[1].notes)


def test_urgent_via_spec_flag_only_is_not_assumed():
    # Job.urgent is the authoritative flag (may be set later via `gpuq urgent`).
    j = dataclasses.replace(job(1, 100), urgent=True)
    out = plan(inp(two_busy_gpus(), [j]))
    assert len(out.drains) == 1


def test_starving_job_that_fits_is_placed_first_and_blocks_others():
    gpus = [gpu(index=1, free_g=100)]
    i = inp(gpus, [job(1, 90, waited_s=H6), job(2, 95)])  # job 2 has higher value
    out = plan(i)
    assert placed(out) == {1: ("local:1",)}
    assert out.drains == ()


def test_urgent_before_starving_before_normal():
    gpus = [gpu(index=1, free_g=100)]
    jobs = [job(1, 90, waited_s=H6 * 2), job(2, 80, urgent=True), job(3, 95)]
    out = plan(inp(gpus, jobs))
    assert placed(out) == {2: ("local:1",)}


def test_starving_order_is_longest_wait_first():
    gpus = [gpu(index=1, free_g=100)]
    jobs = [job(1, 50, waited_s=H6 + 10), job(2, 50, waited_s=H6 + 5000)]
    assert set(placed(plan(inp(gpus, jobs)))) == {2}


def test_urgent_order_is_submission_order():
    gpus = [gpu(index=1, free_g=100)]
    jobs = [job(1, 50, urgent=True, waited_s=10), job(2, 50, urgent=True, waited_s=500)]
    assert set(placed(plan(inp(gpus, jobs)))) == {2}


def test_drain_stability_keeps_previous_gpu_and_since():
    prev = Drain(1, (L1,), "starvation", since=NOW - 600)
    # local:2 now has the smaller shortfall, but the previous drain on local:1 is kept.
    i = inp(two_busy_gpus(), [job(1, 100, waited_s=H6 + 600)], previous_drains=(prev,))
    out = plan(i)
    (d,) = out.drains
    assert d.gpus == (L1,) and d.since == NOW - 600


def test_previous_drain_dropped_when_gpu_no_longer_valid():
    prev = Drain(1, (L1,), "starvation", since=NOW - 600)
    gpus = [gpu(index=1, free_g=30, ok=False), gpu(index=2, free_g=60)]
    out = plan(inp(gpus, [job(1, 100, waited_s=H6 + 600)], previous_drains=(prev,)))
    (d,) = out.drains
    assert d.gpus == (L2,) and d.since == NOW - 600  # new GPU, original since kept


def test_drain_disappears_when_job_placed():
    prev = Drain(1, (L1,), "starvation", since=NOW - 600)
    gpus = [gpu(index=1, free_g=150)]  # space has been freed
    out = plan(inp(gpus, [job(1, 100, waited_s=H6 + 600)], previous_drains=(prev,)))
    assert placed(out) == {1: ("local:1",)}
    assert out.drains == ()


def test_drain_disappears_when_job_vanished():
    prev = Drain(1, (L1,), "starvation", since=NOW - 600)
    out = plan(inp(two_busy_gpus(), [job(2, 10)], previous_drains=(prev,)))
    assert out.drains == ()


def test_single_drain_per_gpu():
    gpus = [gpu(index=1, free_g=30)]
    i = inp(gpus, [job(1, 100, waited_s=H6 + 100), job(2, 100, waited_s=H6 + 50)])
    out = plan(i)
    assert [d.job_id for d in out.drains] == [1]  # longer-waiting job gets the only GPU
    assert any("no drain possible" in n for n in out.explanations[2].notes)


def test_two_starving_jobs_drain_different_gpus():
    i = inp(
        two_busy_gpus(),
        [job(1, 100, waited_s=H6 + 100), job(2, 100, waited_s=H6 + 50)],
    )
    out = plan(i)
    by_job = {d.job_id: d.gpus for d in out.drains}
    assert by_job == {1: (L2,), 2: (L1,)}


def test_drain_tie_breaks_by_host_preference_then_index():
    gpus = [gpu("rtx", 0, free_g=60), gpu("local", 2, free_g=60), gpu("local", 1, free_g=60)]
    ph = {"proj": frozenset({"local", "rtx"})}
    i = inp(
        gpus,
        [job(1, 100, waited_s=H6)],
        project_hosts=ph,
        params=params(host_preference=("local",)),
    )
    assert plan(i).drains[0].gpus == (L1,)
    i = inp(
        gpus,
        [job(1, 100, waited_s=H6)],
        project_hosts=ph,
        params=params(host_preference=("rtx", "local")),
    )
    assert plan(i).drains[0].gpus == (GpuRef("rtx", 0),)


def test_multi_gpu_drain_picks_set_on_one_host_with_smallest_total_shortfall():
    gpus = [
        gpu("local", 1, free_g=10),
        gpu("local", 2, free_g=20),
        gpu("rtx", 0, free_g=60),
        gpu("rtx", 1, free_g=50),
        gpu("rtx", 2, free_g=5),
    ]
    ph = {"proj": frozenset({"local", "rtx"})}
    i = inp(gpus, [job(1, 100, gpus=2, waited_s=H6)], project_hosts=ph)
    (d,) = plan(i).drains
    assert d.gpus == (GpuRef("rtx", 0), GpuRef("rtx", 1))


def test_multi_gpu_starving_placed_when_fits():
    gpus = [gpu(index=1, free_g=100), gpu(index=2, free_g=100)]
    out = plan(inp(gpus, [job(1, 50, gpus=2, waited_s=H6), job(2, 10)]))
    assert placed(out) == {1: ("local:1", "local:2")}


def test_drain_skips_gpu_that_can_never_fit():
    gpus = [gpu(index=1, free_g=10, total_g=40), gpu(index=2, free_g=30, total_g=180)]
    out = plan(inp(gpus, [job(1, 100, waited_s=H6)]))
    assert out.drains[0].gpus == (L2,)


def test_no_drain_when_job_can_never_fit():
    out = plan(inp([gpu(free_g=50, total_g=50)], [job(1, 100, waited_s=H6)]))
    assert out.drains == ()
    assert any("no drain possible" in n for n in out.explanations[1].notes)


def test_no_drain_on_ineligible_hosts():
    gpus = [gpu("local", 1, free_g=30), gpu("rtx", 0, free_g=60)]
    i = inp(gpus, [job(1, 100, waited_s=H6)], project_hosts={"proj": frozenset({"local"})})
    assert plan(i).drains[0].gpus == (L1,)


def test_starving_job_fitting_only_after_stagger_does_not_drain():
    gpus = [gpu(index=1, free_g=150), gpu(index=2, free_g=30)]
    start = StartupInfo(L1, 7, NOW - 5, None, True)
    i = inp(gpus, [job(1, 100, waited_s=H6)], startups=(start,))
    out = plan(i)
    assert out.drains == () and out.placements == ()
    assert any("startup stagger" in n for n in out.explanations[1].notes)


def test_urgent_reason_updates_but_since_kept():
    prev = Drain(1, (L2,), "starvation", since=NOW - 900)
    out = plan(
        inp(two_busy_gpus(), [job(1, 100, waited_s=H6 + 900, urgent=True)], previous_drains=(prev,))
    )
    (d,) = out.drains
    assert d.reason == "urgent" and d.since == NOW - 900


def test_drain_does_not_touch_running_work():
    # Drain only affects placement decisions; reservations stay in the input untouched.
    res = busy(L1, 99, 100, current_g=70)
    i = inp([gpu(index=1, free_g=110)], [job(1, 100, waited_s=H6)], reservations=[res])
    out = plan(i)
    assert out.drains[0].gpus == (L1,) and out.placements == ()
