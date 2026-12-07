"""Reconciliation of active jobs with what the executors report (PLAN §7.6, §15.4, §15.5).

``check_job`` is used both by the per-tick check and by the startup recovery pass
(``run``), so a restarted daemon and a running one apply identical rules:

* RESERVED  : executor says ``gone`` (never launched) -> back to PENDING, reservation dropped;
              ``running`` -> STARTING; ``exited`` -> finalize; ``unknown`` -> flag, keep.
* STARTING/RUNNING:
    - ``exited``  -> finalize (COMPLETED / CANCELLED / OOM / FAILED, reservation released)
    - ``running`` -> keep (STARTING -> RUNNING once VRAM is seen or 30 s passed)
    - ``gone``    -> FAILED with the reason, reservation released (definite evidence only,
                     e.g. a reboot detected through boot_id)
    - ``unknown`` -> ``state_uncertain`` flag, reservation KEPT
* Host unreachable: ``host_unreachable`` flag, reservation kept, re-checked every tick.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from gpuq.contracts.models import ACTIVE_STATES, ExecStatus, Job, JobState

if TYPE_CHECKING:  # pragma: no cover
    from gpuq.core.manager import JobManager

log = logging.getLogger("gpuq.reconcile")

RUNNING_AFTER_S = 30.0


def run(mgr: JobManager) -> None:
    """Startup recovery: classify every non-terminal active job. Placement stays paused
    (``mgr.recovering``) until this returns."""
    now = mgr.now()
    jobs = mgr.db.list_jobs(states=ACTIVE_STATES)
    log.info("recovering %d active job(s)", len(jobs))
    for job in jobs:
        try:
            mgr.db.add_event(
                job.id, now, "recovery", None, None, f"daemon restarted; job was {job.state.value}"
            )
            check_job(mgr, job, now)
        except Exception:  # noqa: BLE001
            log.exception("recovery of job %s failed", job.id)


def check_job(mgr: JobManager, job: Job, now: float) -> Job:
    host = job.assigned[0].host if job.assigned else None
    if host is None:
        if job.state == JobState.RESERVED:
            return mgr.requeue_unlaunched(job, "reservation record missing; re-queued")
        return mgr.fail_job(job, "reservation record missing after restart")
    if host in mgr.host_errors:
        # SSH/host failure: never release on this evidence alone (PLAN §15.5).
        return mgr.set_flags(
            job,
            host_unreachable=True,
            message=f"host {host} unreachable: {mgr.host_errors[host]}",
        )
    executor = mgr.executors.get(host)
    if executor is None:
        return mgr.set_flags(job, state_uncertain=True, message=f"no executor for host {host}")
    try:
        status = executor.status(job.id)
    except Exception as e:  # noqa: BLE001
        log.warning("status of job %s failed: %s", job.id, e)
        status = ExecStatus("unknown", reason=f"status check failed: {e}")

    if status.state == "exited":
        return mgr.finalize(job, status)

    if status.state == "gone":
        reason = status.reason or "process gone"
        if job.state == JobState.RESERVED:
            return mgr.requeue_unlaunched(job, f"not launched ({reason}); re-queued")
        return mgr.fail_job(job, f"process disappeared without exit record: {reason}")

    if status.state == "unknown":
        return mgr.set_flags(
            job,
            state_uncertain=True,
            host_unreachable=False,
            message=f"status unknown: {status.reason or 'unreadable'} (reservation kept)",
        )

    # running
    job = mgr.set_flags(
        job, state_uncertain=False, host_unreachable=False, message="status confirmed running"
    )
    if job.state == JobState.RESERVED:
        job = mgr.db.transition(
            job.id,
            JobState.STARTING,
            now,
            message="launch found running after restart",
            event_type="recovery",
            started_at=job.started_at or now,
        )
        mgr.notify()
    if job.state == JobState.STARTING:
        launched = job.started_at if job.started_at is not None else now
        if mgr.vram_observed(job.id) or now - launched >= RUNNING_AFTER_S:
            job = mgr.db.transition(
                job.id, JobState.RUNNING, now, message="process confirmed running"
            )
            mgr.notify()
    return job
