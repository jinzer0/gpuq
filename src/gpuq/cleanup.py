"""Daily retention cleanup (PLAN §14): finished jobs older than ``job_retention_days`` lose
their DB rows and job directory (logs included, via ``Executor.cleanup``). VRAM profiles are
never deleted. A job whose directory cannot be removed (e.g. remote host unreachable) keeps
its rows and is retried on the next run. Remote hosts are also swept by age through their
agent (``sweep_hosts``)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from gpuq.core.manager import JobManager

log = logging.getLogger("gpuq.cleanup")

CLEANUP_INTERVAL_S = 86400.0
KV_LAST_RUN = "last_cleanup_at"


def run(mgr: JobManager, now: float | None = None) -> int:
    """Delete expired jobs now. Returns the number of jobs removed."""
    now = mgr.now() if now is None else now
    cutoff = now - mgr.config.storage.job_retention_days * 86400.0
    removed = 0
    for job_id in mgr.db.deletable_jobs(cutoff):
        job = mgr.db.get_job(job_id)
        if job is None:
            continue
        extra = mgr.db.get_extra(job_id)
        hosts = {g.host for g in job.assigned}
        hosts.update(mgr.db.previous_hosts(job_id, extra.get("attempt", 0) + 1))
        ok = True
        for host in sorted(hosts):
            ex = mgr.executors.get(host)
            if ex is None:
                continue
            try:
                ex.cleanup(job_id)
            except Exception as e:  # noqa: BLE001
                log.warning("cleanup of job %s on %s failed: %s", job_id, host, e)
                ok = False
        if ok:
            mgr.db.delete_job(job_id)
            removed += 1
    if removed:
        log.info("cleanup removed %d expired job(s)", removed)
    sweep_hosts(mgr)
    return removed


def sweep_hosts(mgr: JobManager) -> None:
    """Age-based sweep on hosts whose executor supports it (remote agents): removes finished
    job dirs and ``failed/`` attempt dirs older than the retention, including ones whose DB
    rows are already gone. Running/unknown jobs are never touched (the agent checks)."""
    days = mgr.config.storage.job_retention_days
    for host, ex in sorted(mgr.executors.items()):
        sweep = getattr(ex, "cleanup_older_than", None)
        if sweep is None or host in mgr.host_errors:
            continue
        try:
            gone = sweep(days)
            if gone:
                log.info("cleanup on %s removed %d old job dir(s)", host, len(gone))
        except Exception as e:  # noqa: BLE001 - retried on the next daily run
            log.warning("age-based cleanup on %s failed: %s", host, e)


def maybe_run(mgr: JobManager, now: float | None = None) -> int | None:
    """Run at most once per day (persisted in the DB so restarts do not repeat it)."""
    now = mgr.now() if now is None else now
    last = mgr.db.kv_get(KV_LAST_RUN)
    if last is not None and now - float(last) < CLEANUP_INTERVAL_S:
        return None
    removed = run(mgr, now)
    mgr.db.kv_set(KV_LAST_RUN, str(now))
    return removed
