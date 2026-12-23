"""CLI <-> daemon protocol over the Unix domain socket (PLAN §4, §13).

Framing
-------
* UTF-8, one JSON object per line (``\\n`` terminated). One request per connection.
* Request:   ``{"v": 1, "cmd": "<command>", "args": {...}}``
* Responses (every line has ``"v": 1``):
    - stream event (0..n lines, only for streaming commands):
      ``{"v": 1, "ok": true, "event": {...}}``
    - final line (always exactly one, last):
      ``{"v": 1, "ok": true, "done": true, "data": {...}}`` or
      ``{"v": 1, "ok": false, "done": true, "error": {"code", "message", "hint"?}}``
* Streaming commands: ``logs`` with ``follow``, ``wait``, ``status`` with ``watch``.
    - ``status`` + ``watch``: events ``{"status": StatusData}`` every ``interval_s``.
    - ``logs`` + ``follow``: first event ``{"lines": [initial tail]}`` (possibly empty, waits
      if the job has not started), then ``{"lines": [new]}``; final ``LogsData`` with
      ``lines: []`` once the job is terminal.
    - ``wait``: ``WaitEvent`` per state change; final ``WaitResult``.

Value conventions in ``args``/``data``
--------------------------------------
* memory: integer MiB, keys end in ``_mib``
* timestamps: ISO 8601 UTC strings (``gpuq.contracts.units.iso_utc``), keys end in ``_at``
* durations: float seconds, keys end in ``_s``
* GPUs: ``"host:index"`` strings
* states: ``JobState`` values (upper case)
* env values whose names contain TOKEN/KEY/SECRET/PASSWORD/CREDENTIAL are masked as
  ``"***"`` in every response (the daemon masks; the CLI never sees raw secrets back).

The CLI's ``--json`` output is the ``data`` object plus ``"schema_version"``; the CLI may
add human-readable siblings (``reserved_mib`` -> ``reserved_h: "45.0G"``).
"""

from __future__ import annotations

import json
import socket
from collections.abc import Iterator
from typing import Any, Literal, TypedDict

from gpuq.contracts.errors import ErrorCode, GpuqError

PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 16 * 1024 * 1024

Command = Literal[
    "submit",
    "status",
    "queue",
    "jobs",
    "show",
    "logs",
    "wait",
    "cancel",
    "retry",
    "urgent",
    "explain",
    "history",
    "profiles",
    "doctor",
    "daemon_status",
    "daemon_stop",
]
COMMANDS: tuple[str, ...] = Command.__args__  # type: ignore[attr-defined]
STREAMING_COMMANDS = frozenset({"logs", "wait", "status"})

# =========================================================================== args


class RetryArgs(TypedDict, total=False):
    oom_retry: bool  # default True
    max_oom_retries: int  # default from config (1)


class SubmitArgs(TypedDict, total=False):
    command: list[str]  # required
    cwd: str  # required
    env: dict[str, str]  # required (captured by CLI)
    project: str  # required (CLI derives from git root name if not given)
    name: str | None
    gpus: int  # default 1
    vram_mib: int | None  # declared per-GPU peak; None with vram_auto
    vram_auto: bool
    margin: float | None
    host: str | None
    after_ok: list[int]
    urgent: bool
    retry: RetryArgs
    idempotency_key: str | None
    profile_key: str | None
    git_head: str | None
    git_dirty: bool | None
    dry_run: bool


class ProjectFilterArgs(TypedDict, total=False):
    project: str | None


class JobsArgs(TypedDict, total=False):
    project: str | None
    states: list[str] | None
    limit: int  # default 50


class HistoryArgs(TypedDict, total=False):
    project: str | None
    limit: int  # default 50
    since_s: float | None  # only jobs finished within this many seconds


class JobIdArgs(TypedDict):
    job_id: int


class ShowArgs(TypedDict, total=False):
    job_id: int
    full: bool


class LogsArgs(TypedDict, total=False):
    job_id: int
    stream: Literal["stdout", "stderr"]  # default stdout
    tail: int | None  # default 50; None = all
    grep: str | None
    raw: bool
    follow: bool  # stream new lines until the job is terminal


class WaitArgs(TypedDict, total=False):
    job_ids: list[int]
    any: bool  # return when the first job finishes (default: all)
    timeout_s: float | None


class CancelArgs(TypedDict, total=False):
    job_id: int | None
    project: str | None  # with all=True: cancel every non-terminal job of the project
    all: bool


class RetryCmdArgs(TypedDict, total=False):
    job_id: int
    vram_mib: int | None  # override declared per-GPU peak


class StatusArgs(TypedDict, total=False):
    project: str | None  # for project_counts focus
    watch: bool
    interval_s: float  # default 2


# =========================================================================== data


class DaemonInfo(TypedDict):
    pid: int
    version: str
    schema_version: int
    started_at: str
    uptime_s: float
    recovering: bool  # True until restart recovery finishes (no new placements)


class GpuStatus(TypedDict):
    gpu: str  # "local:1"
    host: str
    index: int
    uuid: str | None
    model: str
    ok: bool
    error: str | None
    total_mib: int
    used_mib: int
    free_mib: int
    managed_used_mib: int  # attributed to gpuq jobs
    external_used_mib: int  # used - managed
    reserved_mib: int  # sum of reservations
    pending_reservation_mib: int
    effective_free_mib: int
    job_ids: list[int]
    drained_for: int | None  # job id this GPU is drained for
    stagger_until_job: int | None  # startup stagger: waiting on this job to stabilize


class DrainInfo(TypedDict):
    job_id: int
    gpus: list[str]
    reason: Literal["starvation", "urgent"]
    since_at: str


class ProjectCounts(TypedDict):
    running: int  # RESERVED/STARTING/RUNNING
    pending: int
    blocked: int


class StatusData(TypedDict):
    daemon: DaemonInfo
    gpus: list[GpuStatus]
    drains: list[DrainInfo]
    project_counts: dict[str, ProjectCounts]
    totals: dict[str, int]  # total_mib, used_mib, managed_used_mib, reserved_mib, ...


class JobSummary(TypedDict, total=False):
    job_id: int
    project: str
    name: str | None
    state: str
    flags: list[str]  # "state_uncertain", "host_unreachable", "urgent"
    gpus: int
    assigned_gpus: list[str]
    vram_mib: int  # estimated/declared peak per GPU
    reserved_mib_per_gpu: int
    current_mib: int | None  # max over assigned GPUs
    peak_mib: int | None
    submitted_at: str
    started_at: str | None
    finished_at: str | None
    waiting_s: float | None
    runtime_s: float | None
    exit_code: int | None
    retry_count: int
    command: str  # shell-joined, truncated to ~120 chars


class OomInfo(TypedDict, total=False):
    detected: bool
    observed_peak_mib: int | None  # lower bound of true need
    needed_mib: int | None  # lower bound from the OOM message (held + failed allocation)
    reserved_mib: int
    auto_retried: bool
    retries_left: int
    excerpt: list[str]  # matching stderr lines
    suggested_retry: str | None  # e.g. "gpuq retry 7 --vram 56G"
    note: str | None  # e.g. the need exceeds every GPU the job may use


class PeakVsDeclared(TypedDict, total=False):
    peak_mib: int | None
    declared_mib: int
    ratio: float | None
    suggested_vram_mib: int | None  # set when declared >= 2x peak


class JobEvent(TypedDict, total=False):
    at: str
    type: str
    from_state: str | None
    to_state: str | None
    message: str | None


class JobDetail(JobSummary, total=False):
    command_argv: list[str]
    cwd: str
    env: dict[str, str]  # masked
    host_pin: str | None
    after_ok: list[int]
    profile_key: str | None
    git_head: str | None
    git_dirty: bool | None
    margin: float
    retry_policy: RetryArgs
    failure_reason: str | None
    oom: OomInfo | None
    stderr_tail: list[str]  # last lines of stderr for failed jobs
    peak_vs_declared: PeakVsDeclared | None
    events: list[JobEvent]  # only with full=True
    log_paths: dict[str, str]


class SubmitResult(TypedDict, total=False):
    job_id: int | None  # None for dry_run
    state: str
    project: str
    name: str | None
    estimated_peak_vram_mib: int
    reserved_vram_mib: int  # per GPU
    gpus: int
    started: bool  # placed immediately
    assigned_gpus: list[str]
    queued_reason: str | None  # one line when not started
    duplicate: bool  # idempotency key matched an existing job
    dry_run: bool
    candidate_gpus: list[str]  # dry_run: GPUs that could host it now


class LogsData(TypedDict):
    job_id: int
    stream: str
    lines: list[str]
    truncated_lines: int
    file_truncated: bool
    note: str | None


class LogsEvent(TypedDict):
    lines: list[str]


class WaitEvent(TypedDict):
    job_id: int
    state: str


class WaitJobResult(TypedDict):
    job_id: int
    state: str
    exit_code: int | None
    summary: str  # "job 1001 COMPLETED in 1h02m, peak 38.2G / declared 40.0G (96%)"


class WaitResult(TypedDict):
    results: list[WaitJobResult]
    timed_out: bool  # CLI exits 2 when True; else 0 if all COMPLETED else 1


class CancelResult(TypedDict):
    cancelled: list[int]
    already_finished: list[int]


class UrgentResult(TypedDict):
    job_id: int
    state: str
    urgent: bool


class ExplainGpu(TypedDict):
    gpu: str
    effective_free_mib: int
    needed_mib: int
    short_by_mib: int
    reason: str | None


class ExplainData(TypedDict):
    job_id: int
    state: str
    waiting_s: float | None
    summary: str
    gpus: list[ExplainGpu]
    notes: list[str]


class JobsData(TypedDict):
    """Result of ``queue``, ``jobs`` and ``history``."""

    jobs: list[JobSummary]  # queue entries may carry an extra "queued_reason"
    total: int  # matching jobs before ``limit``


class RetryResult(TypedDict):
    job_id: int
    state: str
    reserved_vram_mib: int


class ProfileRow(TypedDict, total=False):
    project: str
    profile_key: str
    gpu_model: str
    gpu_count: int
    peak_vram_mib: int | None
    average_vram_mib: int | None
    oom_peak_vram_mib: int | None
    successful_runs: int
    oom_count: int
    updated_at: str


class ProfilesData(TypedDict):
    profiles: list[ProfileRow]


class DoctorCheck(TypedDict, total=False):
    name: str
    level: Literal["ok", "warn", "error"]
    message: str
    hint: str | None


class DoctorData(TypedDict):
    checks: list[DoctorCheck]


# =========================================================================== framing


def encode(obj: dict[str, Any]) -> bytes:
    return (json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def decode(line: bytes | str) -> dict[str, Any]:
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise GpuqError(ErrorCode.PROTOCOL_ERROR, f"malformed message: {e}") from e
    if not isinstance(obj, dict) or obj.get("v") != PROTOCOL_VERSION:
        raise GpuqError(
            ErrorCode.PROTOCOL_ERROR,
            "protocol version mismatch",
            hint="restart the daemon after upgrading: gpuq daemon stop",
        )
    return obj


def make_request(cmd: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"v": PROTOCOL_VERSION, "cmd": cmd, "args": args or {}}


def make_event(event: dict[str, Any]) -> dict[str, Any]:
    return {"v": PROTOCOL_VERSION, "ok": True, "event": event}


def make_ok(data: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"v": PROTOCOL_VERSION, "ok": True, "done": True, "data": data or {}}


def make_error(err: GpuqError) -> dict[str, Any]:
    return {"v": PROTOCOL_VERSION, "ok": False, "done": True, "error": err.to_dict()}


def send(sock: socket.socket, obj: dict[str, Any]) -> None:
    sock.sendall(encode(obj))


def iter_messages(sock: socket.socket) -> Iterator[dict[str, Any]]:
    """Yield decoded messages from a socket until EOF."""
    buf = b""
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            if buf.strip():
                yield decode(buf)
            return
        buf += chunk
        if len(buf) > MAX_LINE_BYTES and b"\n" not in buf:
            raise GpuqError(ErrorCode.PROTOCOL_ERROR, "message too large")
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if line.strip():
                yield decode(line)


def raise_if_error(msg: dict[str, Any]) -> dict[str, Any]:
    """Return ``data`` of a final ok message, raise ``GpuqError`` for an error message."""
    if not msg.get("ok", False):
        raise GpuqError.from_dict(msg.get("error") or {})
    return msg.get("data") or {}
