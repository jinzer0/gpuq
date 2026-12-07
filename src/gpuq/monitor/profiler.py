"""VRAM profiles (PLAN §10).

key = (project, profile_key or name, gpu_model, gpu_count)

* COMPLETED runs update the success statistics (max peak, mean of peaks, run count).
* OOM runs only update ``oom_peak`` (a LOWER BOUND of the real need, kept separate from the
  success peak) and ``oom_count``.
* ``vram auto`` resolves to ``max(success_peak, oom_peak * 1.25)``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import Job
from gpuq.database import Database

OOM_PEAK_FACTOR = 1.25


def profile_key_for(job: Job) -> str | None:
    return job.spec.profile_key or job.spec.name


def record_success(db: Database, job: Job, gpu_model: str, peak_mib: int | None, now: float):
    key = profile_key_for(job)
    if key is None or not peak_mib or peak_mib <= 0:
        return
    with db.transaction():
        row = db.get_profile(job.spec.project, key, gpu_model, job.spec.gpus)
        runs = int(row["successful_runs"]) if row else 0
        old_peak = row["peak_vram_mib"] if row else None
        old_avg = row["average_vram_mib"] if row else None
        new_peak = max(old_peak or 0, peak_mib)
        new_avg = (
            peak_mib if not runs or old_avg is None else (old_avg * runs + peak_mib) / (runs + 1)
        )
        db.put_profile(
            job.spec.project,
            key,
            gpu_model,
            job.spec.gpus,
            peak_vram_mib=int(new_peak),
            average_vram_mib=int(round(new_avg)),
            successful_runs=runs + 1,
            updated_at=now,
        )


def record_oom(db: Database, job: Job, gpu_model: str, peak_mib: int | None, now: float):
    key = profile_key_for(job)
    if key is None:
        return
    with db.transaction():
        row = db.get_profile(job.spec.project, key, gpu_model, job.spec.gpus)
        old = row["oom_peak_vram_mib"] if row else None
        new_peak = max(old or 0, peak_mib or 0) or None
        db.put_profile(
            job.spec.project,
            key,
            gpu_model,
            job.spec.gpus,
            oom_peak_vram_mib=new_peak,
            oom_count=(int(row["oom_count"]) if row else 0) + 1,
            updated_at=now,
        )


def resolve_auto(
    db: Database,
    project: str,
    key: str | None,
    gpu_models: Iterable[str],
    gpu_count: int,
) -> int:
    """Per-GPU peak estimate for ``--vram auto`` (before margin), or ``NO_PROFILE``.

    ``gpu_models`` are the models of the GPUs the job may run on; the largest estimate over
    the matching profiles is used (conservative)."""
    models = sorted(set(gpu_models))
    hint = f"pass --vram <peak>, e.g. --vram 40G  (profiles: gpuq profiles --project {project})"
    if not key:
        raise GpuqError(
            ErrorCode.NO_PROFILE,
            "--vram auto needs a profile key: pass --name or --profile-key",
            hint=hint,
        )
    best = 0
    for p in db.find_profiles(project, key, models, gpu_count):
        est = max(
            p["peak_vram_mib"] or 0,
            math.ceil((p["oom_peak_vram_mib"] or 0) * OOM_PEAK_FACTOR),
        )
        best = max(best, est)
    if best <= 0:
        raise GpuqError(
            ErrorCode.NO_PROFILE,
            f"no VRAM profile for key '{project}/{key}' on {'/'.join(models) or 'any GPU'} "
            f"x{gpu_count}",
            hint=hint,
        )
    return best
