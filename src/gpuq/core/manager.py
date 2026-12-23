"""Job manager: the daemon's scheduling core (PLAN §4, §7, §8.5, §15).

Synchronous and thread-based on purpose: IPC handlers run in worker threads, one tick thread
drives polling/scheduling. ``JobManager.lock`` serialises everything that mutates job state
or talks to executors (tick, scheduling passes, cancel, retry); read-only views use only the
database lock. All collaborators (engine, GPU backends, executors) are injected through the
Protocols in ``gpuq.contracts.protocols``.
"""

from __future__ import annotations

import logging
import math
import signal as signal_mod
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, replace
from typing import Any

from gpuq.config import Config, HostConfig
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.ipc import GpuStatus
from gpuq.contracts.models import (
    ACTIVE_STATES,
    TERMINAL_STATES,
    WAITING_STATES,
    Drain,
    ExecStatus,
    Explanation,
    GpuRef,
    GpuSnapshot,
    Job,
    JobState,
    Placement,
    ProcInfo,
    Reservation,
    SchedulerInput,
    StartupInfo,
    StateChange,
    compute_reserved_mib,
)
from gpuq.core.components import Components
from gpuq.database import Database
from gpuq.monitor import profiler
from gpuq.monitor.metrics import MetricsRecorder
from gpuq.recovery import oom, reconcile

LAUNCH_INLINE_WAIT_S = 2.0  # normal launches finish inside one tick

log = logging.getLogger("gpuq.manager")

#: a job's attributed VRAM must change by at least this much to count as "still growing"
STAGGER_DELTA_MIB = 64
#: STARTING -> RUNNING even without observed VRAM after this long
RUNNING_AFTER_S = 30.0
STDERR_TAIL_LINES = 200
_GPU_SELECT_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "NVIDIA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
)


@dataclass
class _PollResult:
    host: str
    snaps: list[GpuSnapshot] | None
    error: str | None
    foreign: list[tuple[int, ProcInfo]]
    attr_failed: bool = False


def job_host(job: Job) -> str | None:
    return job.assigned[0].host if job.assigned else None


def _end_time(status: ExecStatus, job: Job, now: float) -> float:
    """When the job really ended: the exit record's time (a job that ended while its host was
    unreachable is noticed later), clamped to [started_at, now] against clock skew."""
    end = status.finished_at
    if end is None:
        return now
    return max(job.started_at or end, min(end, now))


class JobManager:
    def __init__(
        self,
        config: Config,
        components: Components,
        db: Database,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.engine = components.engine
        self.backends = components.backends
        self.executors = components.executors
        self.db = db
        self.clock = clock

        self.lock = threading.RLock()
        self.changed = threading.Condition()
        self.change_seq = 0
        self.wake_event = threading.Event()
        self.stop_event = threading.Event()

        self.recovering = True
        self.started_at = clock()
        self.snapshots: dict[GpuRef, GpuSnapshot] = {}
        self.known_total: dict[GpuRef, int] = {}
        self.host_errors: dict[str, str] = {}
        self.attr_unreliable: set[GpuRef] = set()
        self.explanations: dict[int, Explanation] = {}
        self.drains: tuple[Drain, ...] = ()
        self.last_poll_at: float | None = None
        self.last_tick_at: float | None = None
        self.last_tick_error: str | None = None
        self._vram_seen: dict[tuple[int, GpuRef], tuple[int, float | None]] = {}
        self._last_poll: dict[str, float] = {}
        self._violations: set[tuple[int, str]] = set()
        self._ticket = 0
        self._covered = 0
        self._ticket_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, len(self.backends)), thread_name_prefix="gpuq-poll"
        )
        # Launches run off the tick thread: a slow shim start (up to ~5 min) must not hold
        # ``self.lock``. Results are applied by the tick thread (``_collect_launches``).
        self._launch_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gpuq-launch")
        self._launching: dict[int, tuple[Future[Any], float]] = {}
        self.metrics = MetricsRecorder(
            db, config.monitoring.metrics_interval_s, config.monitoring.metrics_retention_days
        )
        self._last_cleanup_check = 0.0
        self.config_error: str | None = None  # last failed hot reload (config kept)

    # ================================================================== config reload
    def apply_config(self, config: Config, components: Components) -> None:
        """Hot reload: switch to a new config and its backends/executors without a restart.

        Running jobs are unaffected. Executors of hosts that disappeared are kept so jobs
        still running there are tracked to the end; GPUs no longer listed get no new jobs.
        Storage paths cannot change while running (the caller keeps the old ones)."""
        with self.lock:
            executors = dict(components.executors)
            for host, ex in self.executors.items():
                executors.setdefault(host, ex)
            self.config = config
            self.backends = components.backends
            self.executors = executors
            managed = set(config.managed_gpus())
            self.snapshots = {r: s for r, s in self.snapshots.items() if r in managed}
            self._last_poll = {h: t for h, t in self._last_poll.items() if h in self.backends}
            self.host_errors = {h: e for h, e in self.host_errors.items() if h in self.backends}
            old_pool = self._pool
            self._pool = ThreadPoolExecutor(
                max_workers=max(1, len(self.backends)), thread_name_prefix="gpuq-poll"
            )
            old_pool.shutdown(wait=False)
            self.config_error = None
        self.wake()

    # ================================================================== helpers
    def now(self) -> float:
        return self.clock()

    def managed_refs(self) -> tuple[GpuRef, ...]:
        return self.config.managed_gpus()

    def host_cfg(self, host: str) -> HostConfig | None:
        return self.config.hosts.get(host)

    def gpu_model(self, ref: GpuRef) -> str:
        h = self.config.hosts.get(ref.host)
        if h:
            for g in h.gpus:
                if g.physical_index == ref.index:
                    return g.model
        snap = self.snapshots.get(ref)
        return snap.model if snap else "unknown"

    def safety_buffer(self, host: str) -> int:
        h = self.config.hosts.get(host)
        return h.safety_buffer_mib if h else 0

    def gpu_total(self, ref: GpuRef) -> int | None:
        snap = self.snapshots.get(ref)
        if snap is not None and snap.ok and snap.total_mib > 0:
            return snap.total_mib
        return self.known_total.get(ref)

    def notify(self) -> None:
        with self.changed:
            self.change_seq += 1
            self.changed.notify_all()

    def wait_change(self, seq: int, timeout: float) -> None:
        """Block until ``notify`` was called after ``seq`` was read (or timeout/stop)."""
        with self.changed:
            self.changed.wait_for(
                lambda: self.change_seq != seq or self.stop_event.is_set(), timeout
            )

    def wake(self) -> None:
        self.wake_event.set()

    def allowed_hosts(self, project: str, pin: str | None) -> list[HostConfig]:
        allowed = self.config.project_hosts(project)
        return [
            h
            for name, h in self.config.hosts.items()
            if h.enabled and name in allowed and (pin is None or pin == name)
        ]

    def hosts_that_can_ever_fit(
        self, project: str, pin: str | None, n_gpus: int, reserved_mib: int
    ) -> list[str]:
        """Allowed hosts having >= n_gpus GPUs whose (total - safety buffer) >= reservation.
        GPUs of unknown capacity (never polled) are assumed to fit."""
        out = []
        for h in self.allowed_hosts(project, pin):
            fits = 0
            for ref in h.refs():
                total = self.gpu_total(ref)
                if total is None or total - h.safety_buffer_mib >= reserved_mib:
                    fits += 1
            if fits >= n_gpus:
                out.append(h.name)
        return out

    def largest_capacity_mib(self, project: str, pin: str | None) -> int | None:
        best: int | None = None
        for h in self.allowed_hosts(project, pin):
            for ref in h.refs():
                total = self.gpu_total(ref)
                if total is not None:
                    cap = total - h.safety_buffer_mib
                    best = cap if best is None else max(best, cap)
        return best

    # ================================================================== reservations math
    def reliable(self, ref: GpuRef) -> bool:
        snap = self.snapshots.get(ref)
        return (
            snap is not None
            and snap.ok
            and ref not in self.attr_unreliable
            and ref.host not in self.host_errors
        )

    def input_reservations(self) -> tuple[Reservation, ...]:
        out = []
        for r in self.db.active_reservations():
            out.append(replace(r, attribution_reliable=self.reliable(r.gpu)))
        return tuple(out)

    @staticmethod
    def pending_reservation(
        ref: GpuRef, reservations: Iterable[Reservation], exclude_job: int | None = None
    ) -> int:
        return sum(
            max(0, r.reserved_mib - (r.current_mib if r.attribution_reliable else 0))
            for r in reservations
            if r.gpu == ref and r.job_id != exclude_job
        )

    def effective_free(
        self,
        snap: GpuSnapshot,
        reservations: Iterable[Reservation],
        exclude_job: int | None = None,
    ) -> int:
        if not snap.ok:
            return 0
        pend = self.pending_reservation(snap.ref, reservations, exclude_job)
        return max(0, snap.free_mib - pend - self.safety_buffer(snap.ref.host))

    # ================================================================== tick
    def tick(self, force_poll: bool = False) -> None:
        """One iteration: poll, track usage, check active jobs, schedule, bookkeeping."""
        with self.lock:
            now = self.now()
            self._poll(now, force_poll)
            self._update_usage(now)
            if self.recovering:
                reconcile.run(self)
                self.recovering = False
                log.info("recovery complete; placements enabled")
            else:
                self._collect_launches()
                self._check_active(now)
            self._schedule_pass()
            self._housekeeping(now)
            self.last_tick_at = now
        self.notify()

    def _check_active(self, now: float) -> None:
        for job in self.db.list_jobs(states=ACTIVE_STATES):
            if job.id in self._launching:
                continue  # launch in flight: the executor's view is not final yet
            try:
                reconcile.check_job(self, job, now)
            except Exception:  # noqa: BLE001
                log.exception("checking job %s failed", job.id)

    def _housekeeping(self, now: float) -> None:
        try:
            self.metrics.maybe_record(now, self.gpu_status_rows())
        except Exception:  # noqa: BLE001
            log.exception("metrics recording failed")
        if now - self._last_cleanup_check >= 3600.0:
            self._last_cleanup_check = now
            try:
                from gpuq import cleanup

                cleanup.maybe_run(self, now)
            except Exception:  # noqa: BLE001
                log.exception("cleanup failed")

    # ------------------------------------------------------------------ polling
    def _poll_interval(self, host: str) -> float:
        h = self.config.hosts.get(host)
        if h is not None and h.type != "local":
            return self.config.scheduler.remote_poll_interval_s
        return self.config.scheduler.poll_interval_s

    def _poll_host(self, host: str) -> _PollResult:
        backend = self.backends[host]
        executor = self.executors.get(host)
        try:
            snaps = list(backend.snapshot())
        except Exception as e:  # noqa: BLE001 - GpuqError(HOST_UNREACHABLE) or anything else
            msg = e.message if isinstance(e, GpuqError) else f"{type(e).__name__}: {e}"
            return _PollResult(host, None, msg, [])
        attr_failed = False

        def attribute(procs: Sequence[ProcInfo]) -> list[ProcInfo]:
            nonlocal attr_failed
            if executor is None or not procs:
                return list(procs)
            try:
                return list(executor.attribute_processes(procs))
            except Exception as e:  # noqa: BLE001
                log.warning("process attribution failed on %s: %s", host, e)
                attr_failed = True
                return list(procs)

        out: list[GpuSnapshot] = []
        for s in snaps:
            out.append(replace(s, processes=tuple(attribute(s.processes))) if s.processes else s)
        foreign: list[tuple[int, ProcInfo]] = []
        fp = getattr(backend, "foreign_processes", None)
        if callable(fp):
            try:
                raw = fp()
                attributed = attribute([p for _, p in raw])
                foreign = [(idx, p) for (idx, _), p in zip(raw, attributed, strict=True)]
            except Exception as e:  # noqa: BLE001
                log.warning("foreign-process scan failed on %s: %s", host, e)
        return _PollResult(host, out, None, foreign, attr_failed)

    def _failed_snapshot(self, ref: GpuRef, error: str, now: float) -> GpuSnapshot:
        old = self.snapshots.get(ref)
        return GpuSnapshot(
            ref=ref,
            uuid=old.uuid if old else None,
            model=self.gpu_model(ref),
            total_mib=self.known_total.get(ref, 0),
            used_mib=0,
            free_mib=0,
            processes=(),
            ok=False,
            ts=now,
            error=error,
        )

    def _poll(self, now: float, force: bool) -> None:
        due = [
            h
            for h in self.backends
            if force or now - self._last_poll.get(h, -1e18) >= self._poll_interval(h)
        ]
        if not due:
            return
        results = list(self._pool.map(self._poll_host, due))
        new = dict(self.snapshots)
        managed = set(self.managed_refs())
        for res in results:
            self._last_poll[res.host] = now
            refs = [r for r in self.managed_refs() if r.host == res.host]
            if res.snaps is None:
                if res.host not in self.host_errors:
                    log.warning("host %s unreachable: %s", res.host, res.error)
                self.host_errors[res.host] = res.error or "unreachable"
                for ref in refs:
                    new[ref] = self._failed_snapshot(ref, res.error or "host unreachable", now)
                continue
            if res.host in self.host_errors:
                log.info("host %s reachable again", res.host)
            self.host_errors.pop(res.host, None)
            got = {s.ref: s for s in res.snaps if s.ref in managed}
            for ref in refs:
                s = got.get(ref)
                if s is None:
                    s = self._failed_snapshot(ref, "missing from backend snapshot", now)
                elif s.ok and s.total_mib > 0:
                    self.known_total[ref] = s.total_mib
                new[ref] = s
                if res.attr_failed:
                    self.attr_unreliable.add(ref)
                else:
                    self.attr_unreliable.discard(ref)
            self._detect_violations(now, res, got)
        self.snapshots = new
        self.last_poll_at = now

    # ------------------------------------------------------------------ violations (§2.2)
    def _record_violation(self, job_id: int, where: str, pid: int, now: float) -> None:
        key = (job_id, where)
        if key in self._violations:
            return
        self._violations.add(key)
        msg = (
            f"WARNING: process {pid} of job {job_id} is using {where}, which is not assigned "
            "to it (gpuq never kills processes; check the job's CUDA_VISIBLE_DEVICES handling)"
        )
        if not self.db.has_event(job_id, "gpu_violation", f"%{where}%"):
            self.db.add_event(job_id, now, "gpu_violation", None, None, msg)
            log.warning(msg)

    def _detect_violations(self, now: float, res: _PollResult, got: dict) -> None:
        try:
            for idx, p in res.foreign:
                if p.job_id is not None:
                    self._record_violation(
                        p.job_id, f"non-allowlisted GPU {res.host}:{idx}", p.pid, now
                    )
            if not any(p.job_id is not None for s in got.values() for p in s.processes):
                return
            jobs = self.db.get_jobs(
                {p.job_id for s in got.values() for p in s.processes if p.job_id is not None}
            )
            for s in got.values():
                for p in s.processes:
                    if p.job_id is None:
                        continue
                    job = jobs.get(p.job_id)
                    if job and job.state in ACTIVE_STATES and s.ref not in job.assigned:
                        self._record_violation(p.job_id, f"unassigned GPU {s.ref}", p.pid, now)
        except Exception:  # noqa: BLE001
            log.exception("violation detection failed")

    # ------------------------------------------------------------------ usage tracking
    def _update_usage(self, now: float) -> None:
        reservs = self.db.active_reservations()
        if not reservs:
            self._vram_seen.clear()
            return
        peaks: dict[int, int] = {}
        live: set[tuple[int, GpuRef]] = set()
        for r in reservs:
            key = (r.job_id, r.gpu)
            live.add(key)
            snap = self.snapshots.get(r.gpu)
            peaks[r.job_id] = max(peaks.get(r.job_id, 0), r.peak_mib)
            if snap is None or not snap.ok:
                continue
            mine = [p for p in snap.processes if p.job_id == r.job_id]
            cur = sum(p.used_mib for p in mine)
            peak = max(r.peak_mib, cur)
            if cur != r.current_mib or peak != r.peak_mib:
                self.db.set_usage(r.job_id, r.gpu, cur, peak)
            peaks[r.job_id] = max(peaks[r.job_id], peak)
            for p in mine:
                self.db.upsert_process(r.job_id, r.gpu, p.pid, p.start_time, p.used_mib, now)
            prev = self._vram_seen.get(key)
            if prev is None:
                self._vram_seen[key] = (cur, now if cur > 0 else None)
            elif abs(cur - prev[0]) >= STAGGER_DELTA_MIB:
                self._vram_seen[key] = (cur, now)
        for key in list(self._vram_seen):
            if key not in live:
                del self._vram_seen[key]
        jobs = self.db.get_jobs(peaks)
        for jid, peak in peaks.items():
            job = jobs.get(jid)
            if job and peak > (job.observed_peak_mib or 0):
                self.db.update_fields(jid, observed_peak_vram_mib=peak)

    def vram_observed(self, job_id: int) -> bool:
        return any(v[0] > 0 for (jid, _), v in self._vram_seen.items() if jid == job_id)

    def startups(self, now: float, jobs: Iterable[Job] | None = None) -> tuple[StartupInfo, ...]:
        stagger_max = self.config.scheduler.stagger_max_wait_s
        out: list[StartupInfo] = []
        reservs = self.db.active_reservations()
        by_job: dict[int, list[Reservation]] = {}
        for r in reservs:
            by_job.setdefault(r.job_id, []).append(r)
        active = jobs if jobs is not None else self.db.list_jobs(states=ACTIVE_STATES)
        for job in active:
            starting = job.state in (JobState.RESERVED, JobState.STARTING)
            launched = job.started_at if job.started_at is not None else now
            if not starting and now - launched >= stagger_max:
                continue
            if job.state not in ACTIVE_STATES:
                continue
            for r in by_job.get(job.id, []):
                seen = self._vram_seen.get((job.id, r.gpu))
                out.append(
                    StartupInfo(
                        gpu=r.gpu,
                        job_id=job.id,
                        launched_at=launched,
                        vram_last_changed_at=seen[1] if seen else None,
                        still_starting=starting,
                    )
                )
        return tuple(out)

    # ================================================================== flags
    def set_flags(
        self,
        job: Job,
        *,
        state_uncertain: bool | None = None,
        host_unreachable: bool | None = None,
        message: str | None = None,
    ) -> Job:
        fields: dict[str, Any] = {}
        if state_uncertain is not None and state_uncertain != job.state_uncertain:
            fields["state_uncertain"] = state_uncertain
        if host_unreachable is not None and host_unreachable != job.host_unreachable:
            fields["host_unreachable"] = host_unreachable
        if not fields:
            return job
        with self.db.transaction():
            self.db.update_fields(job.id, **fields)
            desc = ", ".join(f"{k}={'on' if v else 'off'}" for k, v in fields.items())
            self.db.add_event(job.id, self.now(), "flag", None, None, message or desc)
        self.notify()
        return replace(job, **fields)

    # ================================================================== finish handling
    def executor_for(self, job: Job) -> Any | None:
        host = job_host(job)
        return self.executors.get(host) if host else None

    def read_stderr_tail(self, job: Job, tail: int = STDERR_TAIL_LINES) -> list[str]:
        ex = self.executor_for(job)
        if ex is None:
            return []
        try:
            return list(ex.read_logs(job.id, stream="stderr", tail=tail, raw=True).lines)
        except Exception as e:  # noqa: BLE001
            log.warning("cannot read stderr of job %s: %s", job.id, e)
            return []

    def can_ever_fit(self, job: Job, reserved_mib: int) -> bool:
        return bool(
            self.hosts_that_can_ever_fit(
                job.spec.project, job.spec.host, job.spec.gpus, reserved_mib
            )
        )

    def finalize(self, job: Job, status: ExecStatus) -> Job:
        """Handle an exit record (PLAN §15.2): OOM/peak -> profile -> release -> retry."""
        now = self.now()
        extra = self.db.get_extra(job.id)
        reservs = self.db.job_reservations(job.id)
        peak = max([job.observed_peak_mib or 0, *(r.peak_mib for r in reservs)]) or None
        code, sig = status.exit_code, status.signal
        fields: dict[str, Any] = {
            "finished_at": _end_time(status, job, now),
            "exit_code": code,
            "observed_peak_vram_mib": peak,
            "state_uncertain": False,
            "host_unreachable": False,
        }
        excerpt: list[str] = []
        tail_lines: list[str] = []
        needed: int | None = None
        if code == 0:
            new_state = JobState.COMPLETED
            message = "exit code 0"
        elif extra.get("cancel_requested"):
            new_state = JobState.CANCELLED
            message = "cancelled by user"
            fields["failure_reason"] = "cancelled by user"
        else:
            tail_lines = self.read_stderr_tail(job)
            excerpt = oom.oom_excerpt(tail_lines, self.config.memory.oom_patterns)
            needed = oom.needed_mib(tail_lines) if excerpt else None
            if excerpt:
                new_state = JobState.OOM
                message = "out of memory detected in stderr"
                fields["failure_reason"] = "CUDA out of memory"
            else:
                new_state = JobState.FAILED
                if code is not None:
                    message = f"exit code {code}"
                elif sig:
                    try:
                        sname = signal_mod.Signals(sig).name
                    except ValueError:
                        sname = str(sig)
                    message = f"killed by signal {sig} ({sname})"
                else:
                    message = status.reason or "no exit code recorded"
                fields["failure_reason"] = message
            fields["last_stderr_tail"] = tail_lines[-30:]
        oom_record: dict[str, Any] | None = None
        if new_state == JobState.OOM:
            oom_record = {
                "at": now,
                "observed_peak_mib": peak,
                "reserved_mib": job.reserved_mib_per_gpu,
                "needed_mib": needed,
                # decided now, while GPU capacities are known (not right after a restart)
                "fits_nowhere": bool(
                    needed and not self.can_ever_fit(job, compute_reserved_mib(needed, job.margin))
                ),
                "excerpt": excerpt,
            }
            fields["last_oom"] = oom_record

        model = self.gpu_model(job.assigned[0]) if job.assigned else "unknown"
        with self.db.transaction():
            updated = self.db.transition(job.id, new_state, now, message=message, **fields)
            self.db.release_reservations(job.id, now, new_state.value)
            if new_state == JobState.COMPLETED:
                profiler.record_success(self.db, job, model, peak, now)
            elif new_state == JobState.OOM:
                oom_peak = max(peak or 0, needed or 0) or None
                profiler.record_oom(self.db, job, model, oom_peak, now)
                updated = self._maybe_auto_retry(updated, now, needed) or updated
        self._forget_vram(job.id)
        self.notify()
        self.wake()
        return updated

    def _maybe_auto_retry(self, job: Job, now: float, needed: int | None = None) -> Job | None:
        """OOM -> PENDING with reservation x multiplier, if the policy allows and it can fit.
        ``needed`` (from the OOM message) is a lower bound: the retry reserves at least that
        plus the job's margin, and is skipped if even that fits no allowed GPU."""
        policy = job.spec.retry
        if not policy.oom_retry or job.retry_count >= policy.max_oom_retries:
            return None
        new_reserved = int(math.ceil(job.reserved_mib_per_gpu * policy.multiplier))
        if needed:
            new_reserved = max(new_reserved, compute_reserved_mib(needed, job.margin))
        if not self.can_ever_fit(job, new_reserved):
            self.db.add_event(
                job.id,
                now,
                "oom_retry_skipped",
                None,
                None,
                f"no retry: {new_reserved} MiB cannot fit any allowed GPU",
            )
            return None
        n = job.retry_count + 1
        return self.db.transition(
            job.id,
            JobState.PENDING,
            now,
            message=(
                f"OOM auto-retry {n}/{policy.max_oom_retries}: reservation "
                f"{job.reserved_mib_per_gpu} -> {new_reserved} MiB per GPU"
            ),
            event_type="oom_retry",
            expect=[JobState.OOM],
            reserved_mib_per_gpu=new_reserved,
            retry_count=n,
            pending_since=now,
            finished_at=None,
            exit_code=None,
            started_at=None,
            observed_peak_vram_mib=None,
            failure_reason=None,
        )

    def _forget_vram(self, job_id: int) -> None:
        for key in [k for k in self._vram_seen if k[0] == job_id]:
            del self._vram_seen[key]

    def fail_job(self, job: Job, reason: str, event_type: str = "state") -> Job:
        """FAILED with ``reason``; releases the reservation (definite evidence only)."""
        now = self.now()
        with self.db.transaction():
            updated = self.db.transition(
                job.id,
                JobState.FAILED,
                now,
                message=reason,
                event_type=event_type,
                finished_at=now,
                failure_reason=reason,
                state_uncertain=False,
                host_unreachable=False,
            )
            self.db.release_reservations(job.id, now, "failed")
        self._forget_vram(job.id)
        self.notify()
        self.wake()
        return updated

    def requeue_unlaunched(self, job: Job, reason: str) -> Job:
        """RESERVED but never launched -> PENDING (reservation dropped)."""
        now = self.now()
        with self.db.transaction():
            self.db.release_reservations(job.id, now, "not launched")
            updated = self.db.transition(
                job.id,
                JobState.PENDING,
                now,
                message=reason,
                event_type="deferred",
                state_uncertain=False,
                host_unreachable=False,
            )
        self._forget_vram(job.id)
        self.notify()
        self.wake()
        return updated

    # ================================================================== scheduling
    def request_pass(self) -> None:
        """Run a scheduling pass now (used after submit/cancel/retry/urgent). Passes started
        after this call's ticket already cover it, so concurrent callers coalesce."""
        with self._ticket_lock:
            self._ticket += 1
            mine = self._ticket
        with self.lock:
            if self._covered >= mine:
                return
            self._schedule_pass()
        self.notify()

    def _build_input(self, now: float, extra_waiting: Job | None = None) -> SchedulerInput:
        waiting = self.db.list_jobs(states=WAITING_STATES, order="submitted_asc")
        if extra_waiting is not None:
            waiting = [*waiting, extra_waiting]
        dep_ids = {d for j in waiting for d in j.spec.after_ok}
        deps = self.db.get_jobs(dep_ids)
        refs = self.managed_refs()
        gpus = tuple(self.snapshots[r] for r in refs if r in self.snapshots)
        projects = {j.spec.project for j in waiting}
        return SchedulerInput(
            now=now,
            gpus=gpus,
            safety_buffer_mib={n: h.safety_buffer_mib for n, h in self.config.hosts.items()},
            active_reservations=self.input_reservations(),
            waiting_jobs=tuple(waiting),
            dependency_states={i: j.state for i, j in deps.items()},
            dependency_hosts=self.db.dependency_hosts(dep_ids),
            project_hosts={p: self.config.project_hosts(p) for p in projects},
            startups=self.startups(now),
            previous_drains=self.drains,
            params=self.config.scheduler.params(),
        )

    def _schedule_pass(self) -> None:
        if self.recovering or not self.snapshots:
            return
        with self._ticket_lock:
            self._covered = self._ticket
        now = self.now()
        for _round in range(3):
            inp = self._build_input(now)
            if not inp.waiting_jobs:
                self.explanations = {}
                self._set_drains((), now)
                return
            try:
                out = self.engine.plan(inp)
            except Exception:  # noqa: BLE001 - a failing engine must not stop the daemon
                log.exception("engine.plan failed; skipping this pass")
                return
            self.explanations = dict(out.explanations)
            self._set_drains(out.drains, now)
            promoted = self._apply_state_changes(out.state_changes, now)
            for pl in out.placements:
                try:
                    self._start_placement(pl)
                except Exception:  # noqa: BLE001
                    log.exception("placement of job %s failed", pl.job_id)
            if not (promoted and not out.placements):
                return

    def _set_drains(self, drains: tuple[Drain, ...], now: float) -> None:
        old = {d.job_id for d in self.drains}
        new = {d.job_id for d in drains}
        for d in drains:
            if d.job_id not in old:
                self.db.add_event(
                    d.job_id,
                    now,
                    "drain_start",
                    None,
                    None,
                    f"drain ({d.reason}) on {','.join(str(g) for g in d.gpus)}",
                )
        for jid in old - new:
            self.db.add_event(jid, now, "drain_end", None, None, "drain released")
        self.drains = tuple(drains)

    def _apply_state_changes(self, changes: Iterable[StateChange], now: float) -> bool:
        promoted = False
        for ch in changes:
            job = self.db.get_job(ch.job_id)
            if job is None or job.state != JobState.BLOCKED:
                continue
            try:
                if ch.new_state == JobState.PENDING:
                    self.db.transition(
                        job.id,
                        JobState.PENDING,
                        now,
                        message=ch.reason,
                        event_type="dependency",
                        pending_since=now,
                    )
                    promoted = True
                elif ch.new_state == JobState.DEPENDENCY_FAILED:
                    self.db.transition(
                        job.id,
                        JobState.DEPENDENCY_FAILED,
                        now,
                        message=ch.reason,
                        event_type="dependency",
                        finished_at=now,
                        failure_reason=ch.reason,
                    )
                else:
                    log.warning("ignoring unsupported state change %s", ch)
            except GpuqError as e:
                log.warning("state change for job %s rejected: %s", job.id, e)
        if changes:
            self.notify()
        return promoted

    # ------------------------------------------------------------------ placement
    def _placement_valid(self, job: Job, gpus: tuple[GpuRef, ...]) -> str | None:
        managed = set(self.managed_refs())
        if len(gpus) != job.spec.gpus or len(set(gpus)) != len(gpus):
            return f"expected {job.spec.gpus} distinct GPUs, got {len(gpus)}"
        if any(g not in managed for g in gpus):
            return "GPU outside the allowlist"
        if len({g.host for g in gpus}) != 1:
            return "GPUs span several hosts"
        host = gpus[0].host
        if host not in self.config.project_hosts(job.spec.project):
            return f"host {host} is not enabled for project {job.spec.project}"
        if job.spec.host is not None and job.spec.host != host:
            return f"job is pinned to host {job.spec.host}"
        if host not in self.executors:
            return f"no executor for host {host}"
        return None

    def _recheck(self, job: Job, gpus: tuple[GpuRef, ...], reserved: int) -> str | None:
        """Pre-launch re-check on a FRESH snapshot (GPU still ok, UUID verified by the
        backend, effective free still sufficient). Returns a reason string on failure."""
        host = gpus[0].host
        try:
            fresh = {s.ref: s for s in self.backends[host].snapshot()}
        except Exception as e:  # noqa: BLE001
            return f"host {host} unreachable before launch: {e}"
        reservs = self.input_reservations()
        for g in gpus:
            s = fresh.get(g)
            if s is None or not s.ok:
                return f"{g} not available before launch ({s.error if s else 'missing'})"
            eff = self.effective_free(s, reservs, exclude_job=job.id)
            if eff < reserved:
                return f"{g} effective free {eff} MiB < reserved {reserved} MiB"
        return None

    def launch_env(self, job: Job, gpus: Sequence[GpuRef]) -> dict[str, str]:
        env = {k: v for k, v in job.spec.env.items() if k not in _GPU_SELECT_VARS}
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g.index) for g in gpus)
        env["GPUQ_JOB_ID"] = str(job.id)
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def _start_placement(self, pl: Placement) -> None:
        job = self.db.get_job(pl.job_id)
        if job is None or job.state != JobState.PENDING:
            return
        gpus = tuple(pl.gpus)
        bad = self._placement_valid(job, gpus)
        if bad:
            log.error("rejecting placement of job %s: %s", job.id, bad)
            return
        now = self.now()
        reserved = job.reserved_mib_per_gpu
        job = self.db.reserve(job.id, gpus, reserved, now)  # atomic: all GPUs or nothing
        self.notify()
        why = self._recheck(job, gpus, reserved)
        if why is not None:
            with self.db.transaction():
                self.db.release_reservations(job.id, now, "recheck failed")
                self.db.transition(
                    job.id,
                    JobState.PENDING,
                    now,
                    message=f"launch deferred: {why}",
                    event_type="deferred",
                )
            self.notify()
            return
        host = gpus[0].host
        executor = self.executors[host]
        # NOTE: a retried job (attempt > 1) is launched again with the SAME job id. The daemon
        # expects the executor/wiring to treat a launch for a job whose previous run has
        # finished as a new attempt (e.g. rotate the old job dir). It never calls ``cleanup``
        # here: that would delete the OOM logs.
        env = self.launch_env(job, gpus)
        fut = self._launch_pool.submit(executor.launch, job, gpus, env)
        fut.add_done_callback(lambda _f: self.wake())
        self._launching[job.id] = (fut, now)
        wait_futures([fut], timeout=LAUNCH_INLINE_WAIT_S)
        if fut.done():
            self._finish_launch(job.id)
        else:
            self.db.add_event(
                job.id,
                now,
                "launching",
                None,
                None,
                "job start is slow; waiting in the background (reservation kept)",
            )

    def _collect_launches(self) -> None:
        for job_id in [j for j, (f, _) in self._launching.items() if f.done()]:
            try:
                self._finish_launch(job_id)
            except Exception:  # noqa: BLE001
                log.exception("finishing launch of job %s failed", job_id)

    def _finish_launch(self, job_id: int) -> None:
        fut, started = self._launching.pop(job_id)
        job = self.db.get_job(job_id)
        if job is None:
            return
        try:
            res = fut.result()
        except GpuqError as e:
            if e.code == ErrorCode.LAUNCH_FAILED:
                self.fail_job(job, f"launch failed: {e.message}", event_type="launch_failed")
                return
            self._launch_uncertain(job, e)
            return
        except Exception as e:  # noqa: BLE001
            self._launch_uncertain(job, e)
            return
        gpus = job.assigned
        job = self.db.transition(
            job.id,
            JobState.STARTING,
            self.now(),
            message=f"launched pid {res.pid} on {','.join(str(g) for g in gpus)}",
            event_type="launched",
            started_at=started,
            launched_at=res.launched_at or started,
            boot_id=res.boot_id,
            launch_pid=res.pid,
            state_uncertain=False,
        )
        self.notify()
        if self.db.get_extra(job.id).get("cancel_requested"):  # cancelled mid-launch
            self._cancel_active(job, self.now())

    def _launch_uncertain(self, job: Job, err: Exception) -> None:
        """Launch outcome unknown: keep the reservation, let status checks decide."""
        log.warning("launch of job %s inconclusive: %s", job.id, err)
        self.set_flags(job, state_uncertain=True, message=f"launch outcome unknown: {err}")

    # ================================================================== user commands
    def cancel_job(self, job_id: int) -> str:
        """Returns 'cancelled' or 'already_finished'. Idempotent."""
        with self.lock:
            job = self.db.get_job(job_id)
            if job is None:
                raise GpuqError(
                    ErrorCode.JOB_NOT_FOUND,
                    f"job {job_id} not found",
                    hint="list jobs with: gpuq jobs",
                )
            if job.state in TERMINAL_STATES:
                return "already_finished"
            now = self.now()
            if job.id in self._launching:
                self.db.update_fields(job.id, cancel_requested=True)
                self.db.add_event(
                    job.id,
                    now,
                    "cancel_requested",
                    None,
                    None,
                    "cancel requested; will cancel as soon as the launch finishes",
                )
            elif job.state in WAITING_STATES:
                self.db.transition(
                    job.id,
                    JobState.CANCELLED,
                    now,
                    message="cancelled by user",
                    finished_at=now,
                    failure_reason="cancelled by user",
                )
            else:
                self._cancel_active(job, now)
        self.notify()
        self.wake()
        return "cancelled"

    def _cancel_active(self, job: Job, now: float) -> None:
        self.db.update_fields(job.id, cancel_requested=True)
        ex = self.executor_for(job)
        done = True
        status: ExecStatus | None = None
        if ex is not None:
            try:
                done = bool(ex.cancel(job.id))
            except Exception as e:  # noqa: BLE001
                log.warning("executor.cancel(%s) failed: %s", job.id, e)
                done = False
            try:
                status = ex.status(job.id)
            except Exception:  # noqa: BLE001
                status = None
        if status is not None and status.state == "exited":
            self.finalize(self.db.get_job(job.id) or job, status)
            return
        if done or (status is not None and status.state == "gone"):
            peak = (
                max(
                    [
                        job.observed_peak_mib or 0,
                        *(r.peak_mib for r in self.db.job_reservations(job.id)),
                    ]
                )
                or None
            )
            with self.db.transaction():
                self.db.transition(
                    job.id,
                    JobState.CANCELLED,
                    now,
                    message="cancelled by user",
                    finished_at=now,
                    failure_reason="cancelled by user",
                    observed_peak_vram_mib=peak,
                    state_uncertain=False,
                )
                self.db.release_reservations(job.id, now, "cancelled")
            self._forget_vram(job.id)
        else:
            self.db.add_event(
                job.id,
                now,
                "cancel_requested",
                None,
                None,
                "cancel requested; process still alive, will finalize on exit",
            )

    def retry_job(self, job_id: int, vram_mib: int | None = None) -> Job:
        from gpuq.contracts.models import RETRYABLE_STATES

        with self.lock:
            job = self.db.get_job(job_id)
            if job is None:
                raise GpuqError(
                    ErrorCode.JOB_NOT_FOUND, f"job {job_id} not found", hint="gpuq jobs"
                )
            if job.state not in RETRYABLE_STATES:
                raise GpuqError(
                    ErrorCode.INVALID_STATE,
                    f"job {job_id} is {job.state.value}; only FAILED/OOM/CANCELLED/"
                    "DEPENDENCY_FAILED jobs can be retried",
                    hint=(
                        f"wait for it: gpuq wait {job_id}"
                        if job.state not in TERMINAL_STATES
                        else "COMPLETED jobs need a new submit"
                    ),
                )
            fields: dict[str, Any] = {}
            if vram_mib is not None:
                if vram_mib <= 0:
                    raise GpuqError(
                        ErrorCode.INVALID_VRAM, "vram must be positive", hint="--vram 40G"
                    )
                reserved = compute_reserved_mib(vram_mib, job.margin)
                if not self.can_ever_fit(job, reserved):
                    cap = self.largest_capacity_mib(job.spec.project, job.spec.host)
                    from gpuq.contracts.units import format_mib

                    raise GpuqError(
                        ErrorCode.VRAM_EXCEEDS_CAPACITY,
                        f"reservation {format_mib(reserved)} per GPU can never fit",
                        hint=f"largest allowed GPU offers {format_mib(cap)}; lower --vram",
                    )
                fields.update(
                    vram_mib=vram_mib,
                    vram_auto=False,
                    estimated_peak_mib=vram_mib,
                    reserved_mib_per_gpu=reserved,
                )
            now = self.now()
            deps = self.db.get_jobs(job.spec.after_ok)
            blocked = any(
                (d := deps.get(i)) is None or d.state != JobState.COMPLETED
                for i in job.spec.after_ok
            )
            new_state = JobState.BLOCKED if blocked else JobState.PENDING
            updated = self.db.transition(
                job.id,
                new_state,
                now,
                message="manual retry" + (f" with vram {vram_mib} MiB" if vram_mib else ""),
                event_type="retry",
                pending_since=now,
                finished_at=None,
                exit_code=None,
                started_at=None,
                observed_peak_vram_mib=None,
                failure_reason=None,
                cancel_requested=False,
                state_uncertain=False,
                host_unreachable=False,
                **fields,
            )
        self.notify()
        self.request_pass()
        return self.db.get_job(updated.id) or updated

    def mark_urgent(self, job_id: int) -> Job:
        with self.lock:
            job = self.db.get_job(job_id)
            if job is None:
                raise GpuqError(
                    ErrorCode.JOB_NOT_FOUND, f"job {job_id} not found", hint="gpuq jobs"
                )
            if job.state not in WAITING_STATES:
                raise GpuqError(
                    ErrorCode.INVALID_STATE,
                    f"job {job_id} is {job.state.value}; urgent applies to PENDING/BLOCKED jobs",
                    hint="submit new work with: gpuq submit --urgent ...",
                )
            if not job.urgent:
                with self.db.transaction():
                    self.db.update_fields(job.id, urgent=True)
                    self.db.add_event(
                        job.id, self.now(), "urgent", None, None, "marked urgent by user"
                    )
        self.notify()
        self.request_pass()
        return self.db.get_job(job_id)  # type: ignore[return-value]

    # ================================================================== dry run
    def plan_hypothetical(self, job: Job) -> tuple[tuple[GpuRef, ...] | None, Explanation | None]:
        """Run the engine on the current state plus one hypothetical waiting job (nothing is
        persisted or launched). Returns (its placement GPUs or None, its explanation)."""
        with self.lock:
            if self.recovering or not self.snapshots:
                return None, None
            inp = self._build_input(self.now(), extra_waiting=job)
            try:
                out = self.engine.plan(inp)
            except Exception:  # noqa: BLE001
                log.exception("engine.plan failed during dry run")
                return None, None
            for pl in out.placements:
                if pl.job_id == job.id:
                    return tuple(pl.gpus), None
            return None, out.explanations.get(job.id)

    def candidate_gpus(self, job: Job) -> list[GpuRef]:
        """GPUs allowed for the job that could host one of its shares right now
        (ignores drains/stagger; a hint for ``--dry-run``)."""
        reservs = self.input_reservations()
        allowed = {h.name for h in self.allowed_hosts(job.spec.project, job.spec.host)}
        out = []
        for ref in self.managed_refs():
            snap = self.snapshots.get(ref)
            if ref.host in allowed and snap is not None and snap.ok:
                if self.effective_free(snap, reservs) >= job.reserved_mib_per_gpu:
                    out.append(ref)
        return out

    # ================================================================== status rows
    def stagger_for(self, ref: GpuRef, now: float, startups: Iterable[StartupInfo]) -> int | None:
        p = self.config.scheduler
        for s in startups:
            if s.gpu != ref:
                continue
            if now - s.launched_at >= p.stagger_max_wait_s:
                continue
            if s.still_starting:
                return s.job_id
            if s.vram_last_changed_at is None or now - s.vram_last_changed_at < p.stagger_stable_s:
                return s.job_id
        return None

    def gpu_status_rows(self) -> list[GpuStatus]:
        now = self.now()
        reservs = self.input_reservations()
        startups = self.startups(now)
        drained: dict[GpuRef, int] = {}
        for d in self.drains:
            for g in d.gpus:
                drained.setdefault(g, d.job_id)
        rows: list[GpuStatus] = []
        for ref in self.managed_refs():
            snap = self.snapshots.get(ref) or self._failed_snapshot(ref, "not polled yet", now)
            mine = [r for r in reservs if r.gpu == ref]
            managed_used = sum(p.used_mib for p in snap.processes if p.job_id is not None)
            rows.append(
                GpuStatus(
                    gpu=str(ref),
                    host=ref.host,
                    index=ref.index,
                    uuid=snap.uuid,
                    model=snap.model,
                    ok=snap.ok,
                    error=snap.error,
                    total_mib=snap.total_mib,
                    used_mib=snap.used_mib,
                    free_mib=snap.free_mib,
                    managed_used_mib=managed_used,
                    external_used_mib=max(0, snap.used_mib - managed_used),
                    reserved_mib=sum(r.reserved_mib for r in mine),
                    pending_reservation_mib=self.pending_reservation(ref, reservs),
                    effective_free_mib=self.effective_free(snap, reservs),
                    job_ids=sorted(r.job_id for r in mine),
                    drained_for=drained.get(ref),
                    stagger_until_job=self.stagger_for(ref, now, startups),
                )
            )
        return rows

    # ================================================================== shutdown
    def shutdown(self) -> None:
        self.stop_event.set()
        self.wake_event.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._launch_pool.shutdown(wait=False)
        self.notify()
