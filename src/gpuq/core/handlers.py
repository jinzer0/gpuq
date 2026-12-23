"""IPC command dispatch (``gpuq.contracts.ipc.COMMANDS``).

A handler returns either a ``data`` dict (single final message) or a generator that yields
stream events (dicts) and *returns* the final ``data`` dict (``wait``, ``logs --follow``,
``status --watch``). Handlers run in worker threads (the manager is thread-safe) and must
honour ``ctx.cancelled`` (set when the client disconnects) and ``mgr.stop_event``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any

from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.ipc import (
    COMMANDS,
    CancelResult,
    LogsData,
    UrgentResult,
    WaitJobResult,
    WaitResult,
)
from gpuq.contracts.models import ACTIVE_STATES, TERMINAL_STATES, Job, JobState
from gpuq.contracts.units import format_duration, format_mib
from gpuq.core import submit as submit_mod
from gpuq.core import views
from gpuq.core.manager import JobManager

log = logging.getLogger("gpuq.handlers")

Stream = Generator[dict[str, Any], None, dict[str, Any]]


@dataclass
class Ctx:
    cancelled: threading.Event = field(default_factory=threading.Event)
    after_response: list[Callable[[], None]] = field(default_factory=list)


def _args(args: Any) -> dict[str, Any]:
    if args is None:
        return {}
    if not isinstance(args, dict):
        raise GpuqError(ErrorCode.PROTOCOL_ERROR, "args must be a JSON object")
    return args


def wait_summary(mgr: JobManager, job: Job) -> str:
    st = job.state
    if st not in TERMINAL_STATES:
        return f"job {job.id} {st.value} (not finished)"
    runtime = (
        (job.finished_at or mgr.now()) - job.started_at if job.started_at is not None else None
    )
    dur = format_duration(runtime) if runtime is not None else None
    peak = job.observed_peak_mib
    declared = job.estimated_peak_mib
    tail = ""
    if peak and declared:
        tail = (
            f", peak {format_mib(peak)} / declared {format_mib(declared)} ({peak / declared:.0%})"
        )
    if st == JobState.COMPLETED:
        return f"job {job.id} COMPLETED in {dur}{tail}"
    if st == JobState.CANCELLED:
        when = f" after {dur}{tail}" if dur else " before it started"
        return f"job {job.id} CANCELLED{when}"
    if st == JobState.DEPENDENCY_FAILED:
        why = job.failure_reason or "a dependency did not complete"
        return f"job {job.id} DEPENDENCY_FAILED: {why}"
    after = f" after {dur}" if dur else ""
    if st == JobState.OOM:
        extra = mgr.db.get_extra(job.id)
        reserved = (extra.get("last_oom") or {}).get("reserved_mib", job.reserved_mib_per_gpu)
        info = views.oom_info(mgr, job, extra)
        head = f"job {job.id} OOM{after}{tail}; reserved {format_mib(reserved)}"
        if info is not None and info.get("note"):
            return f"{head}; {info['note']}"
        if info is not None and info.get("suggested_retry"):
            return f"{head}; retry with: {info['suggested_retry']}"
        sug = views.vram_arg(views.vram_round_up(max(reserved, peak or 0) * 1.25))
        return f"{head}; retry with: gpuq retry {job.id} --vram {sug}"
    reason = f" ({job.failure_reason})" if job.failure_reason else ""
    return f"job {job.id} FAILED{after}{reason}{tail}"


class Handlers:
    def __init__(self, mgr: JobManager, request_stop: Callable[[], None]) -> None:
        self.mgr = mgr
        self.request_stop = request_stop
        self._table: dict[str, Callable[[Ctx, dict[str, Any]], Any]] = {
            "submit": self.submit,
            "status": self.status,
            "queue": self.queue,
            "jobs": self.jobs,
            "show": self.show,
            "logs": self.logs,
            "wait": self.wait,
            "cancel": self.cancel,
            "retry": self.retry,
            "urgent": self.urgent,
            "explain": self.explain,
            "history": self.history,
            "profiles": self.profiles,
            "doctor": self.doctor,
            "daemon_status": self.daemon_status,
            "daemon_stop": self.daemon_stop,
        }
        assert set(self._table) == set(COMMANDS)

    def dispatch(self, cmd: Any, args: Any, ctx: Ctx) -> Any:
        if not isinstance(cmd, str) or cmd not in self._table:
            raise GpuqError(
                ErrorCode.PROTOCOL_ERROR,
                f"unknown command {cmd!r}",
                hint="commands: " + ", ".join(COMMANDS),
            )
        return self._table[cmd](ctx, _args(args))

    # ------------------------------------------------------------------ simple commands
    def submit(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        return dict(submit_mod.submit(self.mgr, a))

    def queue(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        return views.queue_cmd(self.mgr, a)

    def jobs(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        return views.jobs_cmd(self.mgr, a)

    def history(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        return views.history_cmd(self.mgr, a)

    def profiles(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        return views.profiles_cmd(self.mgr, a)

    def show(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        return dict(views.show(self.mgr, a.get("job_id"), bool(a.get("full"))))

    def explain(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        return dict(views.explain(self.mgr, a.get("job_id")))

    def doctor(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        return dict(views.doctor(self.mgr))

    def daemon_status(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        return dict(views.daemon_info(self.mgr))

    def daemon_stop(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        ctx.after_response.append(self.request_stop)
        return {"stopping": True}

    def cancel(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        job_id = a.get("job_id")
        if job_id is not None:
            ids = [views.require_job(self.mgr, job_id).id]
        elif a.get("project") and a.get("all"):
            ids = [
                j.id
                for j in self.mgr.db.list_jobs(project=a["project"])
                if j.state not in TERMINAL_STATES
            ]
        else:
            raise GpuqError(
                ErrorCode.USAGE,
                "cancel needs a job id, or --project P --all",
                hint="gpuq cancel 1001   or   gpuq cancel --project NAME --all",
            )
        res = CancelResult(cancelled=[], already_finished=[])
        for i in ids:
            outcome = self.mgr.cancel_job(i)
            res["cancelled" if outcome == "cancelled" else "already_finished"].append(i)
        return dict(res)

    def retry(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        job = views.require_job(self.mgr, a.get("job_id"))
        vram = a.get("vram_mib")
        if vram is not None and (not isinstance(vram, int) or isinstance(vram, bool)):
            raise GpuqError(
                ErrorCode.INVALID_VRAM, "vram_mib must be an integer", hint="--vram 40G"
            )
        updated = self.mgr.retry_job(job.id, vram)
        return {
            "job_id": updated.id,
            "state": updated.state.value,
            "reserved_vram_mib": updated.reserved_mib_per_gpu,
        }

    def urgent(self, ctx: Ctx, a: dict[str, Any]) -> dict[str, Any]:
        job = views.require_job(self.mgr, a.get("job_id"))
        updated = self.mgr.mark_urgent(job.id)
        return dict(
            UrgentResult(job_id=updated.id, state=updated.state.value, urgent=updated.urgent)
        )

    # ------------------------------------------------------------------ streaming commands
    def status(self, ctx: Ctx, a: dict[str, Any]) -> Any:
        project = a.get("project")
        if not a.get("watch"):
            return dict(views.status_data(self.mgr, project))
        return self._status_watch(ctx, project, max(0.2, float(a.get("interval_s") or 2.0)))

    def _status_watch(self, ctx: Ctx, project: str | None, interval: float) -> Stream:
        last: dict[str, Any] = {}
        while True:
            last = dict(views.status_data(self.mgr, project))
            if ctx.cancelled.is_set() or self.mgr.stop_event.is_set():
                return last
            yield {"status": last}
            if ctx.cancelled.wait(interval) or self.mgr.stop_event.is_set():
                return last

    def wait(self, ctx: Ctx, a: dict[str, Any]) -> Stream:
        ids_raw = a.get("job_ids")
        if (
            not isinstance(ids_raw, list)
            or not ids_raw
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids_raw)
        ):
            raise GpuqError(
                ErrorCode.USAGE, "wait needs one or more job ids", hint="gpuq wait 1001 1002"
            )
        ids = list(dict.fromkeys(ids_raw))
        for i in ids:
            views.require_job(self.mgr, i)
        return self._wait(ctx, ids, bool(a.get("any")), a.get("timeout_s"))

    def _wait(self, ctx: Ctx, ids: list[int], any_mode: bool, timeout_s: Any) -> Stream:
        mgr = self.mgr
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        last: dict[int, str] = {}
        timed_out = False
        while True:
            seq = mgr.change_seq
            jobs = mgr.db.get_jobs(ids)
            for i in ids:
                job = jobs.get(i)
                if job is None:
                    raise GpuqError(ErrorCode.JOB_NOT_FOUND, f"job {i} disappeared")
                prev = last.get(i)
                if prev != job.state.value:
                    last[i] = job.state.value
                    if prev is not None or job.state not in TERMINAL_STATES:
                        yield {"job_id": i, "state": job.state.value}
            finished = [i for i in ids if jobs[i].state in TERMINAL_STATES]
            if (any_mode and finished) or len(finished) == len(ids):
                break
            if ctx.cancelled.is_set() or mgr.stop_event.is_set():
                return {}
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                timed_out = True
                break
            mgr.wait_change(seq, 1.0 if remaining is None else min(1.0, remaining))
        jobs = mgr.db.get_jobs(ids)
        report = (
            [i for i in ids if jobs[i].state in TERMINAL_STATES]
            if any_mode and not timed_out
            else ids
        )
        results = [
            WaitJobResult(
                job_id=i,
                state=jobs[i].state.value,
                exit_code=jobs[i].exit_code,
                summary=wait_summary(mgr, jobs[i]),
            )
            for i in report
        ]
        return dict(WaitResult(results=results, timed_out=timed_out))

    def logs(self, ctx: Ctx, a: dict[str, Any]) -> Any:
        job = views.require_job(self.mgr, a.get("job_id"))
        stream = a.get("stream") or "stdout"
        if stream not in ("stdout", "stderr"):
            raise GpuqError(ErrorCode.USAGE, f"unknown stream {stream!r}", hint="stdout or stderr")
        tail = a.get("tail", 50)
        if a.get("follow"):
            return self._logs_follow(ctx, job.id, stream, tail, a.get("grep"), bool(a.get("raw")))
        return self._read_logs(job, stream, tail, a.get("grep"), bool(a.get("raw")))

    def _read_logs(
        self, job: Job, stream: str, tail: int | None, grep: str | None, raw: bool
    ) -> dict[str, Any]:
        ex = self.mgr.executor_for(job)
        if ex is None:
            return dict(
                LogsData(
                    job_id=job.id,
                    stream=stream,
                    lines=[],
                    truncated_lines=0,
                    file_truncated=False,
                    note=f"job {job.id} has not started ({job.state.value}); no logs yet",
                )
            )
        try:
            chunk = ex.read_logs(job.id, stream=stream, tail=tail, grep=grep, raw=raw)  # type: ignore[arg-type]
        except GpuqError:
            raise
        except Exception as e:  # noqa: BLE001
            raise GpuqError(
                ErrorCode.HOST_UNREACHABLE,
                f"cannot read logs of job {job.id}: {e}",
                hint="retry shortly; check: gpuq doctor",
            ) from e
        return dict(
            LogsData(
                job_id=job.id,
                stream=stream,
                lines=list(chunk.lines),
                truncated_lines=chunk.truncated_lines,
                file_truncated=chunk.file_truncated,
                note=chunk.note,
            )
        )

    @staticmethod
    def _new_lines(prev: list[str], new: list[str]) -> list[str]:
        """Lines of ``new`` after the last occurrence of the tail of ``prev`` (overlap)."""
        if not prev:
            return new
        for k in range(min(len(prev), len(new), 5), 0, -1):
            pat = prev[-k:]
            for p in range(len(new), k - 1, -1):
                if new[p - k : p] == pat:
                    return new[p:]
        return new

    def _logs_follow(
        self, ctx: Ctx, job_id: int, stream: str, tail: Any, grep: Any, raw: bool
    ) -> Stream:
        mgr = self.mgr
        sent: list[str] = []
        first = True
        final: dict[str, Any] = {}
        while True:
            job = mgr.db.get_job(job_id)
            if job is None:
                raise GpuqError(ErrorCode.JOB_NOT_FOUND, f"job {job_id} disappeared")
            terminal = job.state in TERMINAL_STATES
            if mgr.executor_for(job) is not None and job.state not in (
                JobState.PENDING,
                JobState.BLOCKED,
            ):
                data = self._read_logs(job, stream, tail if first else 200, grep, raw)
                lines = data["lines"]
                fresh = lines if first else self._new_lines(sent, lines)
                if first and data.get("note"):
                    final = {k: data[k] for k in ("truncated_lines", "file_truncated", "note")}
                if fresh or first:  # the first event is always sent (initial tail, may be [])
                    yield {"lines": fresh}
                    sent = (sent + fresh)[-10:]
                first = False
            if terminal:
                return dict(
                    LogsData(
                        job_id=job_id,
                        stream=stream,
                        lines=[],
                        truncated_lines=int(final.get("truncated_lines", 0)),
                        file_truncated=bool(final.get("file_truncated", False)),
                        note=final.get("note"),
                    )
                )
            if ctx.cancelled.wait(1.0) or mgr.stop_event.is_set():
                return {}


__all__ = ["Handlers", "Ctx", "wait_summary", "ACTIVE_STATES"]
