"""Best Fit Decreasing fallback (PLAN §8.3) and shared "pick GPUs for one job" logic.

Used when CP-SAT raises, finds nothing, or returns an invalid plan, and by the drain
module to place a starving job immediately when it fits.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from gpuq.contracts.models import GpuRef
from gpuq.scheduler.optimizer import Assignments, Problem


@dataclass
class Residual:
    """Mutable per-GPU remaining capacity and remaining job slots."""

    free: dict[GpuRef, int]
    slots: dict[GpuRef, int]

    @classmethod
    def from_problem(cls, problem: Problem) -> Residual:
        return cls(
            free={s.ref: s.capacity_mib for s in problem.slots},
            slots={s.ref: s.max_jobs for s in problem.slots},
        )

    def take(self, gpus: Iterable[GpuRef], mib: int) -> None:
        for g in gpus:
            self.free[g] -= mib
            self.slots[g] -= 1


def pick_gpus(
    n_gpus: int,
    reserved_mib: int,
    eligible: Iterable[GpuRef],
    residual: Residual,
    host_rank: dict[str, int],
    preferred_hosts: frozenset[str] = frozenset(),
    excluded: frozenset[GpuRef] = frozenset(),
) -> tuple[GpuRef, ...] | None:
    """Best-fit choice of ``n_gpus`` GPUs on one host, or ``None``.

    Per host the ``n_gpus`` GPUs with the smallest leftover (free - reserved) are taken.
    Hosts are ranked by (not preferred, total leftover, host preference rank, name).
    """
    per_host: dict[str, list[tuple[int, int, GpuRef]]] = {}
    for g in eligible:
        if g in excluded or residual.slots.get(g, 0) <= 0:
            continue
        left = residual.free.get(g, 0) - reserved_mib
        if left < 0:
            continue
        per_host.setdefault(g.host, []).append((left, g.index, g))
    best: tuple[tuple, tuple[GpuRef, ...]] | None = None
    for host, entries in per_host.items():
        if len(entries) < n_gpus:
            continue
        entries.sort()
        chosen = entries[:n_gpus]
        key = (
            0 if host in preferred_hosts else 1,
            sum(e[0] for e in chosen),
            host_rank.get(host, len(host_rank)),
            host,
        )
        if best is None or key < best[0]:
            best = (key, tuple(sorted(e[2] for e in chosen)))
    return best[1] if best else None


def solve_bfd(
    problem: Problem,
    host_rank: dict[str, int] | None = None,
    preferred_hosts: frozenset[str] = frozenset(),
) -> Assignments:
    """Best Fit Decreasing by ``estimated_peak x gpus`` (ties: longer wait, lower id)."""
    host_rank = host_rank or {}
    residual = Residual.from_problem(problem)
    out: Assignments = {}
    for item in sorted(problem.items, key=lambda i: (-i.value, -i.wait_units, i.job_id)):
        chosen = pick_gpus(
            item.n_gpus,
            item.reserved_mib,
            sorted(item.eligible),
            residual,
            host_rank,
            preferred_hosts,
        )
        if chosen is not None:
            residual.take(chosen, item.reserved_mib)
            out[item.job_id] = chosen
    return out
