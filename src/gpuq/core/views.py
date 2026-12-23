"""Read-side of the IPC commands: summaries, show, queue/jobs/history, profiles, status,
explain, doctor (PLAN §13, §13A.5, §13A.6, §16). Everything here masks env values."""

from __future__ import annotations

import math
import os
import shlex
from typing import TYPE_CHECKING, Any

from gpuq import SCHEMA_VERSION, __version__
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.ipc import (
    DaemonInfo,
    DoctorCheck,
    DoctorData,
    DrainInfo,
    ExplainData,
    ExplainGpu,
    JobDetail,
    JobEvent,
    JobSummary,
    OomInfo,
    PeakVsDeclared,
    ProfileRow,
    ProjectCounts,
    StatusData,
)
from gpuq.contracts.models import (
    ACTIVE_STATES,
    TERMINAL_STATES,
    WAITING_STATES,
    Job,
    JobState,
    Reservation,
    compute_reserved_mib,
)
from gpuq.contracts.secrets import mask_env
from gpuq.contracts.units import format_duration, format_mib, iso_utc

if TYPE_CHECKING:  # pragma: no cover
    from gpuq.core.manager import JobManager

_MAX_CMD = 120


def require_job(mgr: JobManager, job_id: Any) -> Job:
    if not isinstance(job_id, int) or isinstance(job_id, bool):
        raise GpuqError(ErrorCode.USAGE, "job_id must be an integer", hint="e.g. gpuq show 1001")
    job = mgr.db.get_job(job_id)
    if job is None:
        raise GpuqError(
            ErrorCode.JOB_NOT_FOUND,
            f"job {job_id} not found",
            hint="list jobs with: gpuq jobs  (finished jobs: gpuq history)",
        )
    return job


def _cmd(job: Job) -> str:
    text = shlex.join(job.spec.command)
    return text if len(text) <= _MAX_CMD else text[: _MAX_CMD - 3] + "..."


def vram_round_up(mib: float) -> int:
    """Round up to whole GiB (used for suggested --vram values)."""
    return int(math.ceil(mib / 1024.0)) * 1024


def vram_arg(mib: int) -> str:
    return f"{mib // 1024}G" if mib % 1024 == 0 else f"{mib}M"


def summary(
    mgr: JobManager,
    job: Job,
    now: float | None = None,
    res_by_job: dict[int, list[Reservation]] | None = None,
) -> JobSummary:
    now = mgr.now() if now is None else now
    if res_by_job is None:
        res_by_job = {}
        for r in mgr.db.active_reservations():
            res_by_job.setdefault(r.job_id, []).append(r)
    cur: int | None = None
    if job.state in ACTIVE_STATES:
        mine = res_by_job.get(job.id, [])
        cur = max((r.current_mib for r in mine), default=0)
    flags = []
    if job.state_uncertain:
        flags.append("state_uncertain")
    if job.host_unreachable:
        flags.append("host_unreachable")
    if job.urgent:
        flags.append("urgent")
    if job.started_at is not None:
        waiting = job.started_at - job.submitted_at
    elif job.finished_at is not None:
        waiting = job.finished_at - job.submitted_at
    else:
        waiting = now - job.submitted_at
    runtime = None
    if job.started_at is not None:
        runtime = (job.finished_at if job.finished_at is not None else now) - job.started_at
    return JobSummary(
        job_id=job.id,
        project=job.spec.project,
        name=job.spec.name,
        state=job.state.value,
        flags=flags,
        gpus=job.spec.gpus,
        assigned_gpus=[str(g) for g in job.assigned],
        vram_mib=job.estimated_peak_mib,
        reserved_mib_per_gpu=job.reserved_mib_per_gpu,
        current_mib=cur,
        peak_mib=job.observed_peak_mib,
        submitted_at=iso_utc(job.submitted_at) or "",
        started_at=iso_utc(job.started_at),
        finished_at=iso_utc(job.finished_at),
        waiting_s=max(0.0, waiting),
        runtime_s=None if runtime is None else max(0.0, runtime),
        exit_code=job.exit_code,
        retry_count=job.retry_count,
        command=_cmd(job),
    )


def _res_map(mgr: JobManager) -> dict[int, list[Reservation]]:
    out: dict[int, list[Reservation]] = {}
    for r in mgr.db.active_reservations():
        out.setdefault(r.job_id, []).append(r)
    return out


def job_list(mgr: JobManager, jobs: list[Job], limit: int | None = None) -> dict[str, Any]:
    """``{"jobs": [...], "total": N}``; ``total`` counts matches before ``limit``."""
    now = mgr.now()
    rm = _res_map(mgr)
    items = [summary(mgr, j, now, rm) for j in (jobs if limit is None else jobs[:limit])]
    return {"jobs": items, "total": len(jobs)}


def parse_states(raw: Any) -> list[JobState] | None:
    if raw is None:
        return None
    out = []
    for s in raw:
        try:
            out.append(JobState(str(s).upper()))
        except ValueError:
            raise GpuqError(
                ErrorCode.USAGE,
                f"unknown state {s!r}",
                hint="states: " + ", ".join(x.value for x in JobState),
            ) from None
    return out


def jobs_cmd(mgr: JobManager, args: dict[str, Any]) -> dict[str, Any]:
    states = parse_states(args.get("states"))
    limit = int(args.get("limit") or 50)
    jobs = mgr.db.list_jobs(states=states, project=args.get("project"), order="id_desc")
    return job_list(mgr, jobs, limit)


def queue_cmd(mgr: JobManager, args: dict[str, Any]) -> dict[str, Any]:
    jobs = mgr.db.list_jobs(
        states=WAITING_STATES, project=args.get("project"), order="submitted_asc"
    )
    data = job_list(mgr, jobs)
    for item, job in zip(data["jobs"], jobs, strict=True):
        if job.state == JobState.PENDING or job.state == JobState.BLOCKED:
            item["queued_reason"] = queued_reason(mgr, job)  # type: ignore[typeddict-unknown-key]
    return data


def history_cmd(mgr: JobManager, args: dict[str, Any]) -> dict[str, Any]:
    since_s = args.get("since_s")
    after = None if since_s is None else mgr.now() - float(since_s)
    jobs = mgr.db.list_jobs(
        states=TERMINAL_STATES,
        project=args.get("project"),
        order="finished_desc",
        finished_after=after,
    )
    return job_list(mgr, jobs, int(args.get("limit") or 50))


def profiles_cmd(mgr: JobManager, args: dict[str, Any]) -> dict[str, Any]:
    rows = [
        ProfileRow(
            project=p["project"],
            profile_key=p["profile_key"],
            gpu_model=p["gpu_model"],
            gpu_count=p["gpu_count"],
            peak_vram_mib=p["peak_vram_mib"],
            average_vram_mib=p["average_vram_mib"],
            oom_peak_vram_mib=p["oom_peak_vram_mib"],
            successful_runs=p["successful_runs"],
            oom_count=p["oom_count"],
            updated_at=iso_utc(p["updated_at"]) or "",
        )
        for p in mgr.db.list_profiles(args.get("project"))
    ]
    return {"profiles": rows}


# ----------------------------------------------------------------------------- show


def oom_info(mgr: JobManager, job: Job, extra: dict[str, Any]) -> OomInfo | None:
    lo = extra.get("last_oom")
    if not lo:
        return None
    policy = job.spec.retry
    retries_left = max(0, policy.max_oom_retries - job.retry_count) if policy.oom_retry else 0
    observed = lo.get("observed_peak_mib")
    needed = lo.get("needed_mib")
    reserved = lo.get("reserved_mib", 0)
    suggested = note = None
    if job.state == JobState.OOM:
        bump_mib = vram_round_up(max(reserved, observed or 0, needed or 0) * 1.25)
        if lo.get("fits_nowhere") or (
            needed and not mgr.can_ever_fit(job, compute_reserved_mib(needed, job.margin))
        ):
            note = (
                f"it needs at least {format_mib(needed)} per GPU (from the error message), "
                "more than any GPU it may use: a larger --vram cannot help; "
                "the job must use less memory"
            )
        else:
            suggested = f"gpuq retry {job.id} --vram {vram_arg(bump_mib)}"
    return OomInfo(
        detected=True,
        observed_peak_mib=observed,
        needed_mib=needed,
        note=note,
        reserved_mib=reserved,
        auto_retried=job.retry_count > 0,
        retries_left=retries_left,
        excerpt=list(lo.get("excerpt") or []),
        suggested_retry=suggested,
    )


def peak_vs_declared(job: Job) -> PeakVsDeclared | None:
    peak = job.observed_peak_mib
    if peak is None and job.state not in TERMINAL_STATES:
        return None
    declared = job.estimated_peak_mib
    ratio = (peak / declared) if peak is not None and declared else None
    suggested = None
    if job.state in TERMINAL_STATES and peak and declared >= 2 * peak:
        suggested = vram_round_up(peak * 1.2)
    return PeakVsDeclared(
        peak_mib=peak, declared_mib=declared, ratio=ratio, suggested_vram_mib=suggested
    )


def _events(mgr: JobManager, job_id: int) -> list[JobEvent]:
    return [
        JobEvent(
            at=iso_utc(r["at"]) or "",
            type=r["type"],
            from_state=r["from_state"],
            to_state=r["to_state"],
            message=r["message"],
        )
        for r in mgr.db.events(job_id)
    ]


def show(mgr: JobManager, job_id: Any, full: bool = False) -> JobDetail:
    job = require_job(mgr, job_id)
    extra = mgr.db.get_extra(job.id)
    base = summary(mgr, job)
    detail: JobDetail = JobDetail(**base)  # type: ignore[typeddict-item]
    detail["command_argv"] = list(job.spec.command)
    detail["cwd"] = job.spec.cwd
    detail["env"] = mask_env(job.spec.env)
    detail["host_pin"] = job.spec.host
    detail["after_ok"] = list(job.spec.after_ok)
    detail["profile_key"] = job.spec.profile_key
    detail["git_head"] = job.spec.git_head
    detail["git_dirty"] = job.spec.git_dirty
    detail["margin"] = job.margin
    detail["retry_policy"] = {
        "oom_retry": job.spec.retry.oom_retry,
        "max_oom_retries": job.spec.retry.max_oom_retries,
    }
    detail["failure_reason"] = job.failure_reason
    detail["oom"] = oom_info(mgr, job, extra)
    detail["peak_vs_declared"] = peak_vs_declared(job)
    tail: list[str] = []
    if job.state in (JobState.FAILED, JobState.OOM):
        ex = mgr.executor_for(job)
        if ex is not None:
            try:
                tail = list(ex.read_logs(job.id, stream="stderr", tail=20).lines)
            except Exception:  # noqa: BLE001
                tail = []
        if not tail:
            tail = list(extra.get("last_stderr_tail") or [])[-20:]
    detail["stderr_tail"] = tail
    paths: dict[str, str] = {}
    host = job.assigned[0].host if job.assigned else None
    h = mgr.config.hosts.get(host) if host else None
    if h is not None and h.type == "local":
        base_dir = mgr.config.path(mgr.config.storage.jobs_dir) / str(job.id)
        paths = {"stdout": str(base_dir / "stdout"), "stderr": str(base_dir / "stderr")}
    detail["log_paths"] = paths
    if full:
        detail["events"] = _events(mgr, job.id)
    return detail


# ----------------------------------------------------------------------------- status


def daemon_info(mgr: JobManager) -> DaemonInfo:
    now = mgr.now()
    return DaemonInfo(
        pid=os.getpid(),
        version=__version__,
        schema_version=SCHEMA_VERSION,
        started_at=iso_utc(mgr.started_at) or "",
        uptime_s=max(0.0, now - mgr.started_at),
        recovering=mgr.recovering,
    )


def status_data(mgr: JobManager, project: str | None = None) -> StatusData:
    rows = mgr.gpu_status_rows()
    counts: dict[str, ProjectCounts] = {}
    for r in mgr.db.query(
        "SELECT project, state, COUNT(*) AS n FROM jobs WHERE state IN "
        "('PENDING','BLOCKED','RESERVED','STARTING','RUNNING') GROUP BY project, state"
    ):
        c = counts.setdefault(r["project"], ProjectCounts(running=0, pending=0, blocked=0))
        st = JobState(r["state"])
        if st in ACTIVE_STATES:
            c["running"] += r["n"]
        elif st == JobState.PENDING:
            c["pending"] += r["n"]
        else:
            c["blocked"] += r["n"]
    all_counts = counts
    if project is not None:
        counts = {project: counts.get(project, ProjectCounts(running=0, pending=0, blocked=0))}
    totals = {
        "total_mib": sum(g["total_mib"] for g in rows),
        "used_mib": sum(g["used_mib"] for g in rows),
        "managed_used_mib": sum(g["managed_used_mib"] for g in rows),
        "external_used_mib": sum(g["external_used_mib"] for g in rows),
        "reserved_mib": sum(g["reserved_mib"] for g in rows),
        "pending_reservation_mib": sum(g["pending_reservation_mib"] for g in rows),
        "effective_free_mib": sum(g["effective_free_mib"] for g in rows),
        "gpus_ok": sum(1 for g in rows if g["ok"]),
        "gpus_total": len(rows),
        "running_jobs": sum(c["running"] for c in all_counts.values()),
        "pending_jobs": sum(c["pending"] for c in all_counts.values()),
        "blocked_jobs": sum(c["blocked"] for c in all_counts.values()),
    }
    drains = [
        DrainInfo(
            job_id=d.job_id,
            gpus=[str(g) for g in d.gpus],
            reason=d.reason,
            since_at=iso_utc(d.since) or "",
        )
        for d in mgr.drains
    ]
    return StatusData(
        daemon=daemon_info(mgr), gpus=rows, drains=drains, project_counts=counts, totals=totals
    )


# ----------------------------------------------------------------------------- explain


def shortfalls(mgr: JobManager, job: Job) -> list[ExplainGpu]:
    """Per-GPU view of why ``job`` does not fit now (own computation, engine-independent)."""
    reservs = mgr.input_reservations()
    allowed = mgr.config.project_hosts(job.spec.project)
    drained = {g: d.job_id for d in mgr.drains for g in d.gpus}
    out: list[ExplainGpu] = []
    for ref in mgr.managed_refs():
        snap = mgr.snapshots.get(ref)
        reason: str | None = None
        eff = 0
        if ref.host not in allowed:
            reason = f"host {ref.host} not enabled for project '{job.spec.project}'"
        elif job.spec.host is not None and ref.host != job.spec.host:
            reason = f"job is pinned to host {job.spec.host}"
        elif snap is None or not snap.ok:
            reason = f"GPU query failed: {snap.error if snap else 'not polled yet'}"
        else:
            eff = mgr.effective_free(snap, reservs)
            if ref in drained and drained[ref] != job.id:
                reason = f"drained for job {drained[ref]}"
        need = job.reserved_mib_per_gpu
        out.append(
            ExplainGpu(
                gpu=str(ref),
                effective_free_mib=eff,
                needed_mib=need,
                short_by_mib=max(0, need - eff),
                reason=reason,
            )
        )
    return out


def _blocked_note(mgr: JobManager, job: Job) -> str:
    deps = mgr.db.get_jobs(job.spec.after_ok)
    parts = [
        f"job {i} ({deps[i].state.value})"
        for i in job.spec.after_ok
        if i in deps and deps[i].state != JobState.COMPLETED
    ]
    return "waiting for " + ", ".join(parts) + " to complete" if parts else "dependencies met"


def queued_reason(mgr: JobManager, job: Job, explanation: Any = None, dry: bool = False) -> str:
    """One line for submit results (PLAN §13A.5)."""
    if mgr.recovering:
        return "queued: daemon is recovering after a restart; placement resumes shortly"
    if job.state == JobState.BLOCKED:
        return "queued: " + _blocked_note(mgr, job)
    need = format_mib(job.reserved_mib_per_gpu)
    gpus = job.spec.gpus
    rows = [
        r for r in shortfalls(mgr, job) if r["reason"] is None or r["reason"].startswith("drained")
    ]
    if not mgr.snapshots:
        return "queued: GPU state not polled yet"
    if not rows:
        return f"queued: no usable GPU (needs {need} on {gpus} GPU{'s' if gpus > 1 else ''})"
    if dry and explanation is not None:
        return f"queued: {explanation.summary}"
    best = min(rows, key=lambda r: r["short_by_mib"])
    if best["reason"]:
        return f"queued: {best['gpu']} is {best['reason']}"
    if gpus == 1:
        return (
            f"queued: no GPU has {need} free (best: {best['gpu']} "
            f"{format_mib(best['effective_free_mib'])})"
        )
    return f"queued: needs {need} free on {gpus} GPUs of one host; waiting for space"


def explain(mgr: JobManager, job_id: Any) -> ExplainData:
    job = require_job(mgr, job_id)
    now = mgr.now()
    since = job.pending_since if job.pending_since is not None else job.submitted_at
    waiting = max(0.0, now - since) if job.state in WAITING_STATES else None
    notes: list[str] = []
    gpus: list[ExplainGpu] = []
    if job.state not in WAITING_STATES:
        summary_line = (
            f"job {job.id} is {job.state.value}; nothing to explain"
            if job.state not in ACTIVE_STATES
            else f"job {job.id} is {job.state.value} on " + ",".join(str(g) for g in job.assigned)
        )
    elif mgr.recovering:
        summary_line = f"job {job.id} {job.state.value}: daemon is recovering after a restart"
        notes.append("placement resumes when recovery finishes (seconds)")
    elif job.state == JobState.BLOCKED:
        summary_line = f"job {job.id} BLOCKED: {_blocked_note(mgr, job)}"
        notes.append(
            "starts automatically once all --after-ok jobs COMPLETED; "
            "a failed dependency makes this job DEPENDENCY_FAILED"
        )
    else:
        exp = mgr.explanations.get(job.id)
        gpus = shortfalls(mgr, job)
        if exp is not None and exp.gpus:
            gpus = [
                ExplainGpu(
                    gpu=str(s.gpu),
                    effective_free_mib=s.effective_free_mib,
                    needed_mib=s.needed_mib,
                    short_by_mib=max(0, s.needed_mib - s.effective_free_mib),
                    reason=s.reason,
                )
                for s in exp.gpus
            ]
        gcount = job.spec.gpus
        base = (
            exp.summary
            if exp is not None
            else (
                f"needs {format_mib(job.reserved_mib_per_gpu)} reserved on {gcount} GPU"
                + ("s" if gcount > 1 else "")
            )
        )
        summary_line = f"job {job.id} PENDING {format_duration(waiting)}: {base}"
        if exp is not None:
            notes.extend(exp.notes)
        elif not mgr.snapshots:
            notes.append("GPU state not polled yet")
        notes.append("will start automatically when space frees up")
        drain = next((d for d in mgr.drains if d.job_id == job.id), None)
        if drain is not None:
            notes.append(
                f"draining {','.join(str(g) for g in drain.gpus)} for this job ({drain.reason})"
            )
        if job.retry_count:
            notes.append(
                f"OOM auto-retry {job.retry_count}: reservation raised to "
                f"{format_mib(job.reserved_mib_per_gpu)} per GPU"
            )
        for host, err in mgr.host_errors.items():
            notes.append(f"host {host} unreachable: {err}")
    return ExplainData(
        job_id=job.id,
        state=job.state.value,
        waiting_s=waiting,
        summary=summary_line,
        gpus=gpus,
        notes=notes,
    )


# ----------------------------------------------------------------------------- doctor


def doctor(mgr: JobManager) -> DoctorData:
    checks: list[DoctorCheck] = []

    def add(name: str, level: str, message: str, hint: str | None = None) -> None:
        checks.append(DoctorCheck(name=name, level=level, message=message, hint=hint))  # type: ignore[typeddict-item]

    add("daemon", "ok", f"pid {os.getpid()}, version {__version__}")
    try:
        ok = mgr.db.integrity_ok()
        add(
            "database",
            "ok" if ok else "error",
            f"{mgr.db.path} (schema v{mgr.db.schema_version})"
            if ok
            else "SQLite integrity check failed",
            None if ok else "stop the daemon and restore/remove the database file",
        )
    except Exception as e:  # noqa: BLE001
        add("database", "error", f"cannot query database: {e}")
    if mgr.recovering:
        add(
            "recovery",
            "warn",
            "daemon is still recovering; placement is paused",
            "retry in a few seconds",
        )
    else:
        unc = [j for j in mgr.db.list_jobs(states=ACTIVE_STATES) if j.state_uncertain]
        hun = [j for j in mgr.db.list_jobs(states=ACTIVE_STATES) if j.host_unreachable]
        if unc:
            add(
                "recovery",
                "warn",
                f"{len(unc)} job(s) with uncertain state (reservations kept): "
                + ", ".join(str(j.id) for j in unc),
                "check the host, then wait: the daemon re-checks every poll",
            )
        elif hun:
            add("recovery", "warn", f"{len(hun)} job(s) on unreachable hosts", "check ssh access")
        else:
            add("recovery", "ok", "all active jobs reconciled")
    if mgr.config_error:
        add(
            "config_reload",
            "error",
            f"edited config is invalid, daemon keeps the previous one: {mgr.config_error}",
            "fix the config file; it is re-read automatically",
        )
    for name, h in mgr.config.hosts.items():
        if not h.enabled:
            add(f"host:{name}", "ok", "disabled in config")
            continue
        if name not in mgr.backends:
            add(f"host:{name}", "error", "no GPU backend wired", "check gpuq.wiring")
            continue
        if name not in mgr.executors:
            add(f"host:{name}", "error", "no executor wired", "check gpuq.wiring")
        if name in mgr.host_errors:
            add(
                f"host:{name}",
                "error",
                f"unreachable: {mgr.host_errors[name]}",
                f"check: ssh {h.hostname or name} true" if h.type == "ssh" else None,
            )
            continue
        age = None
        if mgr.last_poll_at is not None:
            age = mgr.now() - mgr.last_poll_at
        if mgr.last_poll_at is None:
            add(f"host:{name}", "warn", "not polled yet")
        elif age is not None and age > 60:
            add(
                f"host:{name}",
                "warn",
                f"last poll {format_duration(age)} ago",
                "the monitor loop may be stuck; see the daemon log",
            )
        else:
            add(f"host:{name}", "ok", "reachable")
        for g in h.gpus:
            ref = next((r for r in h.refs() if r.index == g.physical_index), None)
            snap = mgr.snapshots.get(ref) if ref else None
            if snap is None:
                continue
            label = f"gpu:{ref}"
            if not snap.ok:
                lvl_hint = (
                    "GPU index<->UUID changed: fix the uuid in the config allowlist"
                    if snap.error and "uuid mismatch" in snap.error
                    else "check the driver (nvidia-smi) / host"
                )
                add(label, "error", snap.error or "query failed", lvl_hint)
            elif g.uuid is not None and snap.uuid is not None and snap.uuid != g.uuid:
                add(
                    label,
                    "error",
                    f"uuid mismatch: config {g.uuid}, actual {snap.uuid}",
                    "fix the uuid in the config allowlist",
                )
            else:
                add(
                    label,
                    "ok",
                    f"{snap.model}, {format_mib(snap.total_mib)} total, "
                    f"{format_mib(snap.free_mib)} free",
                )
    return DoctorData(checks=checks)
