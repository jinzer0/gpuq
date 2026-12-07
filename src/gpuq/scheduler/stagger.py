"""Startup stagger (PLAN §8.6).

A GPU is closed for new placements this round while a recently launched job on it is
still starting or its VRAM is still changing. Closing is bounded by
``stagger_max_wait_s`` after launch. (The "at most one new job per GPU per round" rule is
enforced by the engine through per-GPU slot counts.)
"""

from __future__ import annotations

from dataclasses import dataclass

from gpuq.contracts.models import GpuRef, SchedulerInput, StartupInfo


@dataclass(frozen=True)
class StaggerBlock:
    gpu: GpuRef
    job_id: int
    reason: str


def is_blocking(info: StartupInfo, inp: SchedulerInput) -> bool:
    p = inp.params
    if inp.now - info.launched_at >= p.stagger_max_wait_s:
        return False
    if info.still_starting or info.vram_last_changed_at is None:
        return True
    return inp.now - info.vram_last_changed_at < p.stagger_stable_s


def blocked_gpus(inp: SchedulerInput) -> dict[GpuRef, StaggerBlock]:
    """GPUs closed this round. With several blocking startups on one GPU the lowest job
    id is reported."""
    out: dict[GpuRef, StaggerBlock] = {}
    for info in sorted(inp.startups, key=lambda s: (s.gpu, s.job_id)):
        if info.gpu in out or not is_blocking(info, inp):
            continue
        what = "starting" if info.still_starting else "memory not yet stable"
        out[info.gpu] = StaggerBlock(
            gpu=info.gpu,
            job_id=info.job_id,
            reason=f"startup stagger (job {info.job_id} {what})",
        )
    return out
