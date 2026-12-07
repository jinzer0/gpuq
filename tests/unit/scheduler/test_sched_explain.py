from __future__ import annotations

from sched_helpers import NOW, G, gpu, inp, job, params

from gpuq.contracts.models import GpuRef, JobState, Reservation, StartupInfo
from gpuq.scheduler.engine import CpSatEngine

L1 = GpuRef("local", 1)


def test_summary_and_per_gpu_shortfall():
    gpus = [gpu(index=1, free_g=23.4), gpu(index=2, free_g=5.9), gpu("rtx", 0)]
    j = job(1, 60, margin=0.1, waited_s=8000)
    i = inp(
        gpus,
        [j],
        project_hosts={"proj": frozenset({"local"})},
        safety={"local": 0, "rtx": 0},
    )
    ex = CpSatEngine().plan(i).explanations[1]
    assert ex.state == JobState.PENDING
    assert ex.summary == "needs 66.0G reserved on 1 GPU"
    by = {s.gpu: s for s in ex.gpus}
    assert abs(by[L1].effective_free_mib - 23.4 * G) < 2
    assert by[L1].needed_mib == j.reserved_mib_per_gpu
    assert by[L1].reason is None  # plain shortfall
    assert by[GpuRef("rtx", 0)].reason == "host 'rtx' not enabled for project 'proj'"
    assert any("drain starts after 6h" in n and "2h13m" in n for n in ex.notes)


def test_multi_gpu_summary():
    ex = CpSatEngine().plan(inp([gpu(free_g=1)], [job(1, 10, gpus=2)])).explanations[1]
    assert ex.summary == "needs 10.0G reserved on each of 2 GPUs (same host)"
    assert any("same host" in n for n in ex.notes)


def test_effective_free_in_explanation_accounts_for_reservations():
    i = inp(
        [gpu(free_g=100)],
        [job(1, 90)],
        reservations=[Reservation(9, L1, 40 * G)],
    )
    ex = CpSatEngine().plan(i).explanations[1]
    assert ex.gpus[0].effective_free_mib == 60 * G


def test_every_unplaced_waiting_job_explained_and_placed_ones_not():
    i = inp([gpu(index=1)], [job(n, 10) for n in range(1, 4)])
    out = CpSatEngine().plan(i)
    placed_ids = {p.job_id for p in out.placements}
    assert set(out.explanations) == {1, 2, 3} - placed_ids
    ex = next(iter(out.explanations.values()))
    assert ex.gpus[0].reason and "placed here this round" in ex.gpus[0].reason


def test_stagger_reason_and_note():
    i = inp([gpu()], [job(1, 10)], startups=(StartupInfo(L1, 7, NOW - 5, None, True),))
    ex = CpSatEngine().plan(i).explanations[1]
    assert ex.gpus[0].reason == "startup stagger (job 7 starting)"
    assert any("startup stagger" in n for n in ex.notes)


def test_drained_for_other_job_reason():
    gpus = [gpu(index=1, free_g=30)]
    i = inp(gpus, [job(1, 100, waited_s=7 * 3600), job(2, 10)])
    out = CpSatEngine().plan(i)
    assert out.explanations[2].gpus[0].reason == "drained for job 1"
    assert out.explanations[1].gpus[0].reason == "being drained for this job"


def test_urgent_note():
    i = inp([gpu(index=1, free_g=30)], [job(1, 100, urgent=True)])
    ex = CpSatEngine().plan(i).explanations[1]
    assert "urgent: draining local:1" in ex.notes


def test_drain_notes_absent_when_disabled():
    i = inp([gpu(index=1, free_g=30)], [job(1, 100)], params=params(drain_enabled=False))
    ex = CpSatEngine().plan(i).explanations[1]
    assert not any("drain" in n for n in ex.notes)


def test_exceeds_capacity_reason():
    ex = CpSatEngine().plan(inp([gpu(total_g=50, free_g=50)], [job(1, 90)])).explanations[1]
    assert ex.gpus[0].reason.startswith("exceeds usable capacity")


def test_dependency_failed_explanation():
    i = inp(
        [gpu()],
        [job(5, state=JobState.BLOCKED, after_ok=[1])],
        dependency_states={1: JobState.FAILED},
    )
    out = CpSatEngine().plan(i)
    assert out.explanations[5].state == JobState.DEPENDENCY_FAILED
    assert "job 1" in out.explanations[5].summary


def test_explanations_gpus_sorted():
    gpus = [gpu("rtx", 0), gpu(index=2), gpu(index=1)]
    ex = CpSatEngine().plan(inp(gpus, [job(1, 500)])).explanations[1]
    assert [str(s.gpu) for s in ex.gpus] == ["local:1", "local:2", "rtx:0"]
