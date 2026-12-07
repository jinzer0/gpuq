"""Random instance builders, a brute-force reference solver and a plan checker."""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence

from fakes import make_job, make_snapshot

from gpuq.contracts.models import (
    GpuRef,
    Job,
    JobState,
    Reservation,
    SchedulerInput,
    SchedulerOutput,
    SchedulerParams,
)

NOW = 2_000_000.0
G = 1024


def effective_free(inp: SchedulerInput) -> dict[GpuRef, int]:
    out = {}
    for s in inp.gpus:
        pend = sum(
            max(0, r.reserved_mib - (r.current_mib if r.attribution_reliable else 0))
            for r in inp.active_reservations
            if r.gpu == s.ref
        )
        eff = max(0, s.free_mib - pend - inp.safety_buffer_mib.get(s.ref.host, 0))
        out[s.ref] = eff if s.ok else 0
    return out


def random_input(
    rng: random.Random,
    n_jobs: int,
    n_gpus: int,
    hosts: Sequence[str] = ("local", "rtx"),
    multi_gpu: bool = True,
    params: SchedulerParams | None = None,
    with_reservations: bool = True,
) -> SchedulerInput:
    gpus = []
    for k in range(n_gpus):
        host = hosts[0] if k < max(1, (n_gpus * 2) // 3) else hosts[-1]
        idx = sum(1 for g in gpus if g.ref.host == host)
        total = rng.choice([48, 80, 96, 180]) * G
        used = rng.randrange(0, total // 3)
        gpus.append(make_snapshot(host, idx, total_mib=total, used_mib=used, ok=rng.random() > 0.1))
    reservations = []
    if with_reservations:
        for g in gpus:
            if rng.random() < 0.4 and g.used_mib > 0:
                reservations.append(
                    Reservation(
                        10_000 + len(reservations),
                        g.ref,
                        reserved_mib=g.used_mib + rng.randrange(0, 10 * G),
                        current_mib=g.used_mib if rng.random() < 0.8 else 0,
                        attribution_reliable=rng.random() < 0.8,
                    )
                )
    jobs: list[Job] = []
    for n in range(1, n_jobs + 1):
        waited = rng.choice([0, 0, 60, 600, 3600])  # never reaches the 6h drain threshold
        host = rng.choice([None, None, None, hosts[0], hosts[-1]])
        jobs.append(
            make_job(
                n,
                peak_mib=rng.randrange(2 * G, rng.choice([30, 60, 90]) * G),
                margin=rng.choice([0.0, 0.1, 0.25]),
                gpus=rng.choice([1, 1, 2, 2]) if multi_gpu else 1,
                host=host,
                project=rng.choice(["p1", "p2"]),
                submitted_at=NOW - waited,
                pending_since=NOW - waited,
            )
        )
    return SchedulerInput(
        now=NOW,
        gpus=tuple(gpus),
        safety_buffer_mib={h: 1 * G for h in hosts},
        active_reservations=tuple(reservations),
        waiting_jobs=tuple(jobs),
        dependency_states={},
        dependency_hosts={},
        project_hosts={"p1": frozenset(hosts), "p2": frozenset({hosts[0]})},
        params=params or SchedulerParams(drain_enabled=False),
    )


def check_plan(inp: SchedulerInput, out: SchedulerOutput) -> None:
    free = effective_free(inp)
    ok = {s.ref: s.ok for s in inp.gpus}
    jobs = {j.id: j for j in inp.waiting_jobs}
    seen: set[int] = set()
    count: dict[GpuRef, int] = {}
    for p in out.placements:
        assert p.job_id not in seen
        seen.add(p.job_id)
        j = jobs[p.job_id]
        assert j.state == JobState.PENDING
        assert len(p.gpus) == j.spec.gpus and len(set(p.gpus)) == j.spec.gpus
        assert len({g.host for g in p.gpus}) == 1
        allowed = inp.project_hosts.get(j.spec.project, frozenset({"local"}))
        for g in p.gpus:
            assert ok[g]
            assert g.host in allowed
            assert j.spec.host in (None, g.host)
            free[g] -= p.reserved_mib_per_gpu
            count[g] = count.get(g, 0) + 1
    assert all(v >= 0 for v in free.values())
    assert all(c <= 1 for c in count.values())


def brute_force_best_primary(inp: SchedulerInput) -> int:
    """Optimal Σ peak×gpus under one-new-job-per-GPU, effective free, eligibility rules."""
    free = effective_free(inp)
    jobs = sorted(inp.waiting_jobs, key=lambda j: j.id)
    gpus = sorted(free)

    def eligible(j: Job) -> list[GpuRef]:
        allowed = inp.project_hosts.get(j.spec.project, frozenset({"local"}))
        return [
            g
            for g in gpus
            if g.host in allowed
            and j.spec.host in (None, g.host)
            and free[g] >= j.reserved_mib_per_gpu
        ]

    elig = {j.id: eligible(j) for j in jobs}

    def rec(k: int, used: frozenset[GpuRef]) -> int:
        if k == len(jobs):
            return 0
        best = rec(k + 1, used)
        j = jobs[k]
        avail = [g for g in elig[j.id] if g not in used]
        for host in {g.host for g in avail}:
            pool = [g for g in avail if g.host == host]
            for combo in itertools.combinations(pool, j.spec.gpus):
                value = j.estimated_peak_mib * j.spec.gpus
                best = max(best, value + rec(k + 1, used | frozenset(combo)))
        return best

    return rec(0, frozenset())
