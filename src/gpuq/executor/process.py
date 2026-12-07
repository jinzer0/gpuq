"""``/proc``-based process helpers for the local executor (PLAN section 7.4, 12.4).

Only processes owned by the current uid are ever inspected for their environment or
signalled. PID reuse is guarded with the process start time (clock ticks since boot).
"""

from __future__ import annotations

import os
import signal
from collections.abc import Iterable, Mapping

from gpuq.contracts import jobdir

_TAG = b"GPUQ_JOB_ID="


def list_pids() -> list[int]:
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    return [int(n) for n in names if n.isdigit()]


def proc_uid(pid: int) -> int | None:
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return None


def proc_pgid(pid: int) -> int | None:
    fields = jobdir.proc_stat_fields(pid)
    if fields is None or len(fields) < 3:
        return None
    return int(fields[2])  # stat field 5


def is_zombie(pid: int) -> bool:
    fields = jobdir.proc_stat_fields(pid)
    return fields is not None and fields[0] == "Z"


def read_job_tag(pid: int) -> int | None:
    """``GPUQ_JOB_ID`` of ``pid`` from ``/proc/<pid>/environ``.

    ``None`` if untagged, gone, not owned by the current uid, or unreadable
    (PermissionError). The environ is the one the process was exec'ed with.
    """
    if proc_uid(pid) != os.getuid():
        return None
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            data = f.read()
    except (OSError, ValueError):
        return None
    for item in data.split(b"\0"):
        if item.startswith(_TAG):
            try:
                return int(item[len(_TAG) :])
            except ValueError:
                return None
    return None


def find_job_processes(
    job_id: int,
    min_start_time: int | None = 0,
    sid: int | None = None,
    exclude: Iterable[int] = (),
) -> list[int]:
    """Live (non-zombie) current-uid processes belonging to ``job_id``.

    A process belongs to the job if it carries the ``GPUQ_JOB_ID`` tag, or (if ``sid`` is
    given) lives in session ``sid``; in both cases its start time must be
    ``>= min_start_time`` (guards against PID reuse and stale tags).
    """
    skip = set(exclude)
    skip.add(os.getpid())
    me = os.getuid()
    floor = min_start_time or 0
    found: list[int] = []
    for pid in list_pids():
        if pid in skip or proc_uid(pid) != me:
            continue
        fields = jobdir.proc_stat_fields(pid)
        if fields is None or len(fields) < 20 or fields[0] == "Z":
            continue
        if int(fields[19]) < floor:
            continue
        if sid is not None and int(fields[3]) == sid:
            found.append(pid)
        elif read_job_tag(pid) == job_id:
            found.append(pid)
    return found


def attribute_pid(
    pid: int,
    start_time: int | None = None,
    session_jobs: Mapping[int, int] | None = None,
) -> int | None:
    """Job id of ``pid``: env tag first, then session id via ``session_jobs`` (sid -> id).

    If ``start_time`` is given and differs from the live process, the PID was reused
    and ``None`` is returned.
    """
    fields = jobdir.proc_stat_fields(pid)
    if fields is None or len(fields) < 20:
        return None
    if start_time is not None and int(fields[19]) != start_time:
        return None
    tag = read_job_tag(pid)
    if tag is not None:
        return tag
    if session_jobs:
        return session_jobs.get(int(fields[3]))
    return None


def signal_process(pid: int, sig: int, min_start_time: int | None = None) -> bool:
    """Send ``sig`` to ``pid`` only if it is ours and started at/after ``min_start_time``.

    Uses a pidfd when available so the verified process is the one signalled.
    Returns True if a signal was sent.
    """
    if pid == os.getpid():
        return False
    pidfd: int | None = None
    try:
        pidfd = os.pidfd_open(pid)
    except (AttributeError, OSError):
        pidfd = None
    try:
        if proc_uid(pid) != os.getuid():
            return False
        st = jobdir.proc_start_time(pid)
        if st is None or (min_start_time is not None and st < min_start_time):
            return False
        try:
            if pidfd is not None:
                signal.pidfd_send_signal(pidfd, sig)
            else:
                os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            return False
        return True
    finally:
        if pidfd is not None:
            os.close(pidfd)


def kill_group(pgid: int, sig: int, leader_start_time: int | None) -> bool:
    """``killpg(pgid)`` after verifying that the group leader ``pgid`` is the process we
    started (start time match, current uid, still its own group leader)."""
    if leader_start_time is None or pgid <= 1 or pgid == os.getpgrp():
        return False
    if proc_uid(pgid) != os.getuid() or not jobdir.proc_alive(pgid, leader_start_time):
        return False
    if proc_pgid(pgid) != pgid:
        return False
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True
