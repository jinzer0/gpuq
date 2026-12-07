"""Job directory format and shim CLI contract. STDLIB ONLY (copied to remote hosts).

Layout of ``<jobs_dir>/<job_id>/`` (created by the launcher; mode 0700)::

    spec.json    0600  written by the launcher BEFORE starting the shim (contains env!)
    meta.json          written by the shim once the job process is spawned
    exit.json          written by the shim when the job ends (or launch fails)
    stdout, stderr     job output (size-capped by the shim)

Shim CLI (implemented by task B in ``gpuq/executor/shim.py``)::

    python3 shim.py <job_dir>

* Reads ``<job_dir>/spec.json`` (``ShimSpec``), detaches (double fork + setsid), spawns the
  job as a new session leader, writes ``meta.json``, then the *invoking* process exits:
  exit 0 once ``meta.json`` exists; non-zero (message on stderr, ``exit.json`` with
  ``error`` written) if the job could not be spawned.
* The detached shim waits for the job and writes ``exit.json`` atomically.
* The shim forces these env vars over ``spec.env``: ``GPUQ_JOB_ID``,
  ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, ``CUDA_VISIBLE_DEVICES=<gpu_indices>``,
  ``PYTHONUNBUFFERED=1``.
* Remote hosts install ``shim.py`` next to ``jobdir.py``; the shim imports this module with
  ``from gpuq.contracts import jobdir`` falling back to ``import jobdir``.

All JSON files carry ``format_version``. Readers must accept every version <= their own
``FORMAT_VERSION``; an unknown (newer) version means "state uncertain, keep reservation".
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Any

FORMAT_VERSION = 1

SPEC_FILE = "spec.json"
META_FILE = "meta.json"
EXIT_FILE = "exit.json"
STDOUT_FILE = "stdout"
STDERR_FILE = "stderr"

# Env vars the shim always overrides.
JOB_ID_ENV = "GPUQ_JOB_ID"


class UnknownFormatVersion(Exception):
    """File written by a newer gpuq; caller should mark the job state-uncertain."""


@dataclass
class ShimSpec:
    job_id: int
    command: list[str]
    cwd: str
    env: dict[str, str]
    gpu_indices: list[int]
    log_max_bytes: int = 200 * 1024 * 1024  # per stream; head dropped when exceeded
    format_version: int = FORMAT_VERSION


@dataclass
class JobMeta:
    job_id: int
    pid: int  # job leader (session leader; sid == pid)
    pid_start_time: int | None  # clock ticks since boot
    shim_pid: int
    shim_start_time: int | None
    boot_id: str
    launched_at: float
    gpu_indices: list[int] = field(default_factory=list)
    format_version: int = FORMAT_VERSION


@dataclass
class ExitRecord:
    job_id: int
    exit_code: int | None  # None if killed by signal or never started
    signal: int | None
    finished_at: float
    error: str | None = None  # launch failure description
    format_version: int = FORMAT_VERSION


# --------------------------------------------------------------------------- IO helpers


def write_atomic(path: str, data: str | bytes, mode: int = 0o644) -> None:
    """Write via temp file + fsync + rename (readers never see partial content)."""
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=d)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def write_json_atomic(path: str, obj: Any, mode: int = 0o644) -> None:
    payload = asdict(obj) if hasattr(obj, "__dataclass_fields__") else obj
    write_atomic(path, json.dumps(payload, sort_keys=True), mode)


def read_json(path: str) -> dict[str, Any] | None:
    """Return parsed JSON, ``None`` if the file does not exist.

    Raises ``UnknownFormatVersion`` if ``format_version`` is newer than ours.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    if int(data.get("format_version", 1)) > FORMAT_VERSION:
        raise UnknownFormatVersion(f"{path}: format_version {data.get('format_version')}")
    return data


def _load(cls: type, data: dict[str, Any] | None):
    if data is None:
        return None
    known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
    return cls(**known)


def read_spec(job_dir: str) -> ShimSpec | None:
    return _load(ShimSpec, read_json(os.path.join(job_dir, SPEC_FILE)))


def read_meta(job_dir: str) -> JobMeta | None:
    return _load(JobMeta, read_json(os.path.join(job_dir, META_FILE)))


def read_exit(job_dir: str) -> ExitRecord | None:
    return _load(ExitRecord, read_json(os.path.join(job_dir, EXIT_FILE)))


# --------------------------------------------------------------------------- attempts
#
# A retried job (OOM auto-retry or `gpuq retry`) reuses its job id. Before relaunching, the
# previous run's directory ``<id>`` is moved to ``failed/<id>.a<k>`` (k = 1, 2, ...) so its logs
# survive and the launch is not mistaken for a duplicate. Attempt dirs are never scanned
# for attribution (non-numeric names) and are removed together with the job on cleanup.


FAILED_ATTEMPTS_DIR = "failed"  # <jobs_dir>/failed/<id>.a<k>: earlier attempts of retried jobs


def failed_attempts_dir(jobs_dir: str) -> str:
    return os.path.join(jobs_dir, FAILED_ATTEMPTS_DIR)


def attempt_dirs(jobs_dir: str, job_id: int) -> list[str]:
    """Paths of rotated attempt dirs of ``job_id`` (under ``<jobs_dir>/failed``), oldest
    first."""
    base = failed_attempts_dir(jobs_dir)
    prefix = f"{int(job_id)}.a"
    try:
        names = os.listdir(base)
    except FileNotFoundError:
        return []
    found = [
        (int(n[len(prefix) :]), n)
        for n in names
        if n.startswith(prefix) and n[len(prefix) :].isdigit()
    ]
    return [os.path.join(base, n) for _, n in sorted(found)]


def rotate_job_dir(jobs_dir: str, job_id: int) -> str | None:
    """Move ``<jobs_dir>/<id>`` to the next ``<jobs_dir>/failed/<id>.a<k>``; return the new
    path, or None if there is nothing to rotate. The caller must have verified the run is
    finished. Everything under ``failed/`` is a finished earlier attempt and safe to delete."""
    src = os.path.join(jobs_dir, str(int(job_id)))
    if not os.path.isdir(src):
        return None
    base = failed_attempts_dir(jobs_dir)
    os.makedirs(base, mode=0o700, exist_ok=True)
    k = len(attempt_dirs(jobs_dir, job_id)) + 1
    while os.path.exists(os.path.join(base, f"{int(job_id)}.a{k}")):
        k += 1
    dst = os.path.join(base, f"{int(job_id)}.a{k}")
    os.rename(src, dst)
    return dst


def is_attempt_dir_name(name: str) -> bool:
    head, sep, tail = name.partition(".a")
    return bool(sep) and head.isdigit() and tail.isdigit()


# --------------------------------------------------------------------------- /proc helpers


def boot_id() -> str:
    with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
        return f.read().strip()


def proc_stat_fields(pid: int) -> list[str] | None:
    """Fields of /proc/<pid>/stat after the ``comm`` field (index 0 == field 3 'state').

    Returns None if the process does not exist.
    """
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            raw = f.read()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    # comm may contain spaces/parentheses: split at the LAST ')'.
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    return raw[rparen + 2 :].split()


def proc_start_time(pid: int) -> int | None:
    """Start time in clock ticks since boot (stat field 22)."""
    fields = proc_stat_fields(pid)
    if fields is None or len(fields) < 20:
        return None
    return int(fields[19])  # field 22 -> index 22 - 3 = 19


def proc_session_id(pid: int) -> int | None:
    """Session id (stat field 6)."""
    fields = proc_stat_fields(pid)
    if fields is None or len(fields) < 4:
        return None
    return int(fields[3])  # field 6 -> index 3


def proc_alive(pid: int, start_time: int | None) -> bool:
    """True if ``pid`` exists, is not a zombie, and (if given) matches ``start_time``."""
    fields = proc_stat_fields(pid)
    if fields is None:
        return False
    if fields[0] == "Z":
        return False
    if start_time is not None and int(fields[19]) != start_time:
        return False
    return True


def now() -> float:
    return time.time()
