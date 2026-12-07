"""Submit validation, VRAM resolution, idempotency and dry-run (PLAN §10.1, §13, §13A.5)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.ipc import SubmitResult
from gpuq.contracts.models import (
    ACTIVE_STATES,
    Job,
    JobSpec,
    JobState,
    RetryPolicy,
    compute_reserved_mib,
)
from gpuq.contracts.units import format_mib
from gpuq.monitor import profiler

if TYPE_CHECKING:  # pragma: no cover
    from gpuq.core.manager import JobManager

SUBMIT_EXAMPLE = "gpuq submit --vram 40G -- python train.py"


@dataclass(frozen=True)
class Prepared:
    spec: JobSpec
    estimated_peak_mib: int
    margin: float
    reserved_mib: int
    spec_hash: str


def _usage(msg: str, hint: str | None = None) -> GpuqError:
    return GpuqError(ErrorCode.USAGE, msg, hint=hint)


def compute_spec_hash(a: dict[str, Any]) -> str:
    """Identity of a submission for idempotency (env/git info excluded: they may drift
    between an agent's retries without being a different request)."""
    keys = (
        "command",
        "cwd",
        "project",
        "name",
        "gpus",
        "vram_mib",
        "vram_auto",
        "margin",
        "host",
        "after_ok",
        "urgent",
        "retry",
        "profile_key",
    )
    canon = {k: a.get(k) for k in keys}
    canon["after_ok"] = sorted(a.get("after_ok") or [])
    canon["gpus"] = a.get("gpus", 1)
    canon["retry"] = a.get("retry") or {}
    return hashlib.sha256(json.dumps(canon, sort_keys=True, default=str).encode()).hexdigest()


def _basic(a: dict[str, Any]) -> None:
    cmd = a.get("command")
    if (
        not isinstance(cmd, list)
        or not cmd
        or not all(isinstance(c, str) for c in cmd)
        or not cmd[0]
    ):
        raise GpuqError(
            ErrorCode.MISSING_COMMAND,
            "no command given",
            hint=f"put the command after --, e.g. {SUBMIT_EXAMPLE}",
        )
    if not isinstance(a.get("project"), str) or not a["project"].strip():
        raise _usage("project is required", "pass --project NAME (default: git repository name)")
    if not isinstance(a.get("cwd"), str) or not a["cwd"]:
        raise _usage("cwd is required")
    gpus = a.get("gpus", 1)
    if not isinstance(gpus, int) or isinstance(gpus, bool) or gpus < 1:
        raise _usage(f"--gpus must be an integer >= 1 (got {gpus!r})", "e.g. --gpus 2")
    if not isinstance(a.get("env", {}), dict):
        raise _usage("env must be an object")
    for dep in a.get("after_ok") or []:
        if not isinstance(dep, int) or isinstance(dep, bool):
            raise _usage(f"--after-ok expects job ids, got {dep!r}", "e.g. --after-ok 1001,1002")


def prepare(mgr: JobManager, a: dict[str, Any]) -> Prepared:
    """Validate a submission and resolve its VRAM numbers. Raises ``GpuqError``."""
    _basic(a)
    cfg = mgr.config
    project: str = a["project"].strip()
    gpus: int = a.get("gpus", 1)
    pin: str | None = a.get("host") or None

    if pin is not None:
        if pin not in cfg.hosts:
            raise GpuqError(
                ErrorCode.UNKNOWN_HOST,
                f"unknown host {pin!r}",
                hint=f"configured hosts: {', '.join(sorted(cfg.hosts))}",
            )
        if pin not in cfg.project_hosts(project):
            raise GpuqError(
                ErrorCode.HOST_NOT_ENABLED,
                f"host {pin!r} is not enabled for project {project!r}",
                hint=(
                    f"enable it in config: projects.{project}.{pin}.enabled: true "
                    f"(allowed now: {', '.join(sorted(cfg.project_hosts(project))) or 'none'})"
                ),
            )
    allowed = mgr.allowed_hosts(project, pin)
    if not allowed:
        raise GpuqError(
            ErrorCode.HOST_NOT_ENABLED,
            f"no host is enabled for project {project!r}",
            hint=f"configure projects.{project}.<host>.enabled: true in the gpuq config",
        )
    most = max(len(h.gpus) for h in allowed)
    if gpus > most:
        best = max(allowed, key=lambda h: len(h.gpus))
        raise GpuqError(
            ErrorCode.TOO_MANY_GPUS,
            f"requested {gpus} GPUs but no allowed host has more than {most}",
            hint=f"use --gpus {most} or fewer (host {best.name} has {most})",
        )

    after_ok = tuple(dict.fromkeys(a.get("after_ok") or []))
    if after_ok:
        known = mgr.db.get_jobs(after_ok)
        missing = [i for i in after_ok if i not in known]
        if missing:
            raise GpuqError(
                ErrorCode.UNKNOWN_DEPENDENCY,
                f"unknown dependency job id(s): {', '.join(map(str, missing))}",
                hint="list job ids with: gpuq jobs",
            )

    margin = a.get("margin")
    if margin is None:
        margin = cfg.memory.reservation_margin
    if not isinstance(margin, (int, float)) or isinstance(margin, bool) or margin < 0:
        raise _usage(f"--margin must be >= 0 (got {margin!r})", "e.g. --margin 0.15")
    margin = float(margin)

    vram_mib = a.get("vram_mib")
    vram_auto = bool(a.get("vram_auto"))
    key = a.get("profile_key") or a.get("name")
    if vram_mib is not None:
        if not isinstance(vram_mib, int) or isinstance(vram_mib, bool) or vram_mib <= 0:
            raise GpuqError(
                ErrorCode.INVALID_VRAM,
                f"declared VRAM must be a positive integer MiB (got {vram_mib!r})",
                hint="e.g. --vram 40G",
            )
        est = vram_mib
        vram_auto = False
    elif vram_auto:
        models = {g.model for h in allowed for g in h.gpus}
        est = profiler.resolve_auto(mgr.db, project, key, models, gpus)
    else:
        raise GpuqError(
            ErrorCode.INVALID_VRAM,
            "no VRAM given: every job needs --vram",
            hint="pass --vram <peak per GPU>, e.g. --vram 40G (or --vram auto after one run)",
        )

    reserved = compute_reserved_mib(est, margin)
    if not mgr.hosts_that_can_ever_fit(project, pin, gpus, reserved):
        cap = mgr.largest_capacity_mib(project, pin)
        raise GpuqError(
            ErrorCode.VRAM_EXCEEDS_CAPACITY,
            f"reservation {format_mib(reserved)} per GPU "
            f"({format_mib(est)} + {margin:.0%} margin) can never fit any allowed GPU",
            hint=(
                f"largest usable GPU is {format_mib(cap)} after the safety buffer; "
                "lower --vram/--margin or use --gpus N to split across GPUs"
            ),
        )

    r = a.get("retry") or {}
    rp = cfg.memory.retry_policy()
    retry = RetryPolicy(
        oom_retry=bool(r.get("oom_retry", rp.oom_retry)),
        max_oom_retries=max(0, int(r.get("max_oom_retries", rp.max_oom_retries))),
        multiplier=rp.multiplier,
    )
    git_dirty = a.get("git_dirty")
    spec = JobSpec(
        command=tuple(a["command"]),
        cwd=a["cwd"],
        env={str(k): str(v) for k, v in (a.get("env") or {}).items()},
        project=project,
        name=a.get("name") or None,
        gpus=gpus,
        vram_mib=vram_mib,
        vram_auto=vram_auto,
        margin=margin,
        host=pin,
        after_ok=after_ok,
        urgent=bool(a.get("urgent")),
        retry=retry,
        idempotency_key=a.get("idempotency_key") or None,
        profile_key=a.get("profile_key") or None,
        git_head=a.get("git_head"),
        git_dirty=None if git_dirty is None else bool(git_dirty),
    )
    return Prepared(spec, est, margin, reserved, compute_spec_hash(a))


def result_for(mgr: JobManager, job: Job, *, duplicate: bool = False) -> SubmitResult:
    from gpuq.core import views

    started = job.state in ACTIVE_STATES or job.started_at is not None
    res = SubmitResult(
        job_id=job.id,
        state=job.state.value,
        project=job.spec.project,
        name=job.spec.name,
        estimated_peak_vram_mib=job.estimated_peak_mib,
        reserved_vram_mib=job.reserved_mib_per_gpu,
        gpus=job.spec.gpus,
        started=started,
        assigned_gpus=[str(g) for g in job.assigned],
        queued_reason=None,
        duplicate=duplicate,
        dry_run=False,
    )
    if job.state in (JobState.PENDING, JobState.BLOCKED):
        res["queued_reason"] = views.queued_reason(mgr, job)
    return res


def submit(mgr: JobManager, a: dict[str, Any]) -> SubmitResult:
    _basic(a)
    if a.get("dry_run"):
        return dry_run(mgr, a)
    project = a["project"].strip()
    key = a.get("idempotency_key") or None
    spec_hash = compute_spec_hash(a)
    if key:
        found = mgr.db.find_by_idempotency(project, key)
        if found is not None:
            return _duplicate(mgr, found, spec_hash, key)
    prep = prepare(mgr, a)
    now = mgr.now()
    with mgr.db.transaction():
        if key:  # re-check inside the write transaction: concurrent submits stay unique
            found = mgr.db.find_by_idempotency(project, key)
            if found is not None:
                return _duplicate(mgr, found, spec_hash, key)
        deps = mgr.db.get_jobs(prep.spec.after_ok)
        blocked = any(deps[i].state != JobState.COMPLETED for i in prep.spec.after_ok)
        job_id = mgr.db.insert_job(
            prep.spec,
            state=JobState.BLOCKED if blocked else JobState.PENDING,
            estimated_peak_mib=prep.estimated_peak_mib,
            margin=prep.margin,
            reserved_mib=prep.reserved_mib,
            now=now,
            spec_hash=prep.spec_hash,
        )
    mgr.notify()
    mgr.request_pass()
    mgr.wake()
    job = mgr.db.get_job(job_id)
    assert job is not None
    return result_for(mgr, job)


def _duplicate(
    mgr: JobManager, found: tuple[Job, str | None], spec_hash: str, key: str
) -> SubmitResult:
    job, old_hash = found
    if old_hash != spec_hash:
        raise GpuqError(
            ErrorCode.IDEMPOTENCY_CONFLICT,
            f"idempotency key {key!r} was already used for a different submission (job {job.id})",
            hint=f"use a new --idempotency-key, or inspect the existing job: gpuq show {job.id}",
        )
    return result_for(mgr, job, duplicate=True)


def dry_run(mgr: JobManager, a: dict[str, Any]) -> SubmitResult:
    """Evaluate a hypothetical plan without persisting anything."""
    prep = prepare(mgr, a)
    with mgr.lock:
        now = mgr.now()
        hypo_id = mgr.db.max_job_id() + 1
        deps = mgr.db.get_jobs(prep.spec.after_ok)
        blocked = any(deps[i].state != JobState.COMPLETED for i in prep.spec.after_ok)
        job = Job(
            id=hypo_id,
            spec=prep.spec,
            state=JobState.BLOCKED if blocked else JobState.PENDING,
            submitted_at=now,
            estimated_peak_mib=prep.estimated_peak_mib,
            margin=prep.margin,
            reserved_mib_per_gpu=prep.reserved_mib,
            pending_since=now,
            urgent=prep.spec.urgent,
        )
        placement, explanation = mgr.plan_hypothetical(job)
        candidates = mgr.candidate_gpus(job)
    from gpuq.core import views

    started = placement is not None
    assigned = [str(g) for g in placement] if placement else []
    res = SubmitResult(
        job_id=None,
        state=job.state.value,
        project=prep.spec.project,
        name=prep.spec.name,
        estimated_peak_vram_mib=prep.estimated_peak_mib,
        reserved_vram_mib=prep.reserved_mib,
        gpus=prep.spec.gpus,
        started=started,
        assigned_gpus=assigned,
        queued_reason=None if started else views.queued_reason(mgr, job, explanation, dry=True),
        duplicate=False,
        dry_run=True,
        candidate_gpus=[str(g) for g in sorted(set(candidates) | set(placement or ()))],
    )
    return res
