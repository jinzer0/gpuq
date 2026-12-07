from __future__ import annotations

from sched_helpers import NOW, gpu, inp, job, params, placed

from gpuq.contracts.models import GpuRef, StartupInfo
from gpuq.scheduler.engine import CpSatEngine
from gpuq.scheduler.stagger import blocked_gpus

L1 = GpuRef("local", 1)
L2 = GpuRef("local", 2)


def _i(startups, jobs=()):
    return inp([gpu(index=1), gpu(index=2)], jobs, startups=tuple(startups))


def _info(gpu_ref=L1, launched_ago=10.0, changed_ago=None, starting=False, job_id=7):
    return StartupInfo(
        gpu=gpu_ref,
        job_id=job_id,
        launched_at=NOW - launched_ago,
        vram_last_changed_at=None if changed_ago is None else NOW - changed_ago,
        still_starting=starting,
    )


def test_still_starting_blocks():
    assert L1 in blocked_gpus(_i([_info(starting=True, changed_ago=100)]))


def test_no_vram_observed_yet_blocks():
    assert L1 in blocked_gpus(_i([_info(changed_ago=None)]))


def test_vram_still_changing_blocks_then_stable_releases():
    assert L1 in blocked_gpus(_i([_info(changed_ago=19.9)]))  # < stagger_stable_s (20)
    assert L1 not in blocked_gpus(_i([_info(changed_ago=20.0)]))


def test_max_wait_releases_even_if_unstable():
    assert L1 in blocked_gpus(_i([_info(launched_ago=119.9, starting=True)]))
    assert L1 not in blocked_gpus(_i([_info(launched_ago=120.0, starting=True)]))


def test_block_reason_names_job():
    blk = blocked_gpus(_i([_info(starting=True, job_id=7)]))[L1]
    assert blk.job_id == 7 and "job 7" in blk.reason and "startup stagger" in blk.reason


def test_other_gpu_unaffected_and_engine_skips_blocked_gpu():
    i = _i([_info(starting=True)], [job(1, 10)])
    assert placed(CpSatEngine().plan(i)) == {1: ("local:2",)}


def test_blocked_gpu_reported_in_explanation():
    i = inp([gpu(index=1)], [job(1, 10)], startups=(_info(starting=True),))
    out = CpSatEngine().plan(i)
    assert out.placements == ()
    (s,) = out.explanations[1].gpus
    assert s.reason == "startup stagger (job 7 starting)"


def test_one_new_job_per_gpu_per_round():
    i = inp([gpu(index=1), gpu(index=2)], [job(n, 10) for n in range(1, 6)])
    out = CpSatEngine().plan(i)
    assert len(out.placements) == 2
    assert len({g for p in out.placements for g in p.gpus}) == 2


def test_multi_gpu_job_counts_on_each_gpu():
    i = inp(
        [gpu(index=1), gpu(index=2), gpu(index=3)],
        [job(1, 10, gpus=2), job(2, 10), job(3, 10)],
    )
    out = CpSatEngine().plan(i)
    used = [g for p in out.placements for g in p.gpus]
    assert len(used) == len(set(used)) <= 3


def test_stagger_params_respected():
    p = params(stagger_stable_s=5.0, stagger_max_wait_s=30.0)
    i = inp([gpu(index=1)], startups=(_info(changed_ago=6.0),), params=p)
    assert not blocked_gpus(i)
