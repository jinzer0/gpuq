#!/usr/bin/env python3
"""gpuq-agent: single-file, stdlib-only helper run on remote hosts (Python >= 3.8 syntax).

Every command prints exactly ONE JSON object on stdout. Success objects carry
``format_version``; failures are ``{"format_version": 1, "error": {"code", "message",
"hint"}}`` with a non-zero exit status.

Commands (global options first: ``--jobs-dir``, ``--shim``, ``--nvidia-smi``)::

    version
    gpus    --indices 0[,1]
    launch  --job-id N            (ShimSpec JSON on stdin; idempotent via mkdir)
    status  --job-id N
    cancel  --job-id N [--grace S]
    logs    --job-id N [--stream stdout|stderr] [--tail N] [--grep RE] [--raw]
    cleanup (--older-than-days D | --job-id N)

The job directory layout and the shim CLI (``python3 shim.py <job_dir>``) are defined in
``jobdir.py`` which is installed next to this file (fallback: ``gpuq.contracts.jobdir``).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

AGENT_VERSION = "0.1.0"
RESPONSE_FORMAT_VERSION = 1

_HERE = os.path.dirname(os.path.abspath(__file__))


def _import_jobdir():
    try:
        import jobdir  # installed layout: next to this file

        return jobdir
    except ImportError:
        pass
    try:
        from gpuq.contracts import jobdir

        return jobdir
    except ImportError:
        pass
    sys.path.insert(0, os.path.join(_HERE, os.pardir, "contracts"))  # source checkout
    import jobdir

    return jobdir


jobdir = _import_jobdir()

DEFAULT_JOBS_DIR = "~/.local/share/gpuq/jobs"
MAX_LINE_CHARS = 2000
GREP_SCAN_CAP_BYTES = 64 * 1024 * 1024
SHIM_TIMEOUT_S = 310.0
CLK_TCK = os.sysconf("SC_CLK_TCK")


class AgentError(Exception):
    def __init__(self, code: str, message: str, hint: str = "", exit_status: int = 1) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.exit_status = exit_status


# --------------------------------------------------------------------------- helpers


def _read_job_files(job_dir):
    """(meta, exit) with UnknownFormatVersion/corruption mapped to AgentError."""
    try:
        return jobdir.read_meta(job_dir), jobdir.read_exit(job_dir)
    except jobdir.UnknownFormatVersion as e:
        raise AgentError("UNKNOWN_FORMAT", str(e), "upgrade the gpuq agent on this host") from e
    except (ValueError, TypeError, OSError) as e:
        raise AgentError("CORRUPT_JOB_DIR", f"unreadable job files: {e}", "inspect it") from e


def _job_dir(jobs_dir, job_id):
    return os.path.join(jobs_dir, str(int(job_id)))


def _meta_dict(meta):
    return {
        "job_id": meta.job_id,
        "pid": meta.pid,
        "pid_start_time": meta.pid_start_time,
        "shim_pid": meta.shim_pid,
        "shim_start_time": meta.shim_start_time,
        "boot_id": meta.boot_id,
        "launched_at": meta.launched_at,
        "gpu_indices": list(meta.gpu_indices),
        "format_version": meta.format_version,
    }


def _same_uid(pid):
    try:
        return os.stat(f"/proc/{pid}").st_uid == os.getuid()
    except OSError:
        return False


def _list_pids():
    out = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for n in names:
        if n.isdigit():
            out.append(int(n))
    return out


def _proc_job_tag(pid):
    """GPUQ_JOB_ID from /proc/<pid>/environ (same uid only), else None."""
    if not _same_uid(pid):
        return None
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            blob = f.read()
    except OSError:
        return None
    prefix = (jobdir.JOB_ID_ENV + "=").encode()
    for item in blob.split(b"\0"):
        if item.startswith(prefix):
            try:
                return int(item[len(prefix) :])
            except ValueError:
                return None
    return None


def _boot_time_epoch():
    try:
        with open("/proc/stat", encoding="ascii") as f:
            for line in f:
                if line.startswith("btime "):
                    return float(line.split()[1])
    except OSError:
        pass
    return None


def _proc_start_epoch(pid, btime):
    st = jobdir.proc_start_time(pid)
    if st is None or btime is None:
        return None
    return btime + st / CLK_TCK


def _is_live(pid):
    """Exists and not a zombie."""
    f = jobdir.proc_stat_fields(pid)
    return f is not None and f[0] != "Z"


# --------------------------------------------------------------------------- version


def cmd_version(a):
    return {
        "agent_version": AGENT_VERSION,
        "python": ".".join(str(x) for x in sys.version_info[:3]),
        "jobdir_format_version": jobdir.FORMAT_VERSION,
        "uid": os.getuid(),
        "hostname": socket.gethostname(),
        "boot_id": jobdir.boot_id(),
        "jobs_dir": a.jobs_dir,
        "shim": a.shim,
        "shim_present": os.path.isfile(a.shim),
        "jobdir_file": getattr(jobdir, "__file__", None),
    }


# --------------------------------------------------------------------------- gpus


def _mib(value):
    v = value.strip()
    try:
        return int(float(v))
    except ValueError:
        return None  # "[N/A]", "[Not Supported]", ...


def _csv_rows(text):
    rows = []
    for row in csv.reader(io.StringIO(text), skipinitialspace=True):
        row = [c.strip() for c in row]
        if row and any(row):
            rows.append(row)
    return rows


def parse_gpu_rows(text):
    """nvidia-smi --query-gpu CSV -> {index: dict}. Memory fields None when not available."""
    gpus = {}
    for row in _csv_rows(text):
        if len(row) < 6 or not row[0].isdigit():
            continue
        idx = int(row[0])
        gpus[idx] = {
            "index": idx,
            "uuid": row[1] or None,
            "name": row[2],
            "total_mib": _mib(row[3]),
            "used_mib": _mib(row[4]),
            "free_mib": _mib(row[5]),
        }
    return gpus


def parse_app_rows(text):
    """nvidia-smi --query-compute-apps CSV -> [(gpu_uuid, pid, used_mib)]."""
    apps = []
    for row in _csv_rows(text):
        if len(row) < 3 or not row[1].isdigit():
            continue
        used = _mib(row[2])
        apps.append((row[0], int(row[1]), 0 if used is None else used))
    return apps


def _run_smi(smi, query_args, timeout=20.0):
    cmd = list(smi) + query_args
    try:
        p = subprocess.run(
            cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError:
        raise AgentError(
            "NVIDIA_SMI_MISSING",
            f"{smi[0]} not found",
            "install the NVIDIA driver or pass --nvidia-smi",
        ) from None
    except subprocess.TimeoutExpired:
        return None, "nvidia-smi timed out"
    except OSError as e:
        return None, f"nvidia-smi failed to run: {e}"
    if p.returncode != 0:
        msg = (p.stderr or p.stdout or "").strip().splitlines()
        return None, f"nvidia-smi exit {p.returncode}: {msg[0] if msg else 'no output'}"
    return p.stdout, None


def _running_job_sessions(jobs_dir):
    """{session_id: job_id} for unfinished jobs of this boot whose leader is alive."""
    out = {}
    try:
        names = os.listdir(jobs_dir)
        bid = jobdir.boot_id()
    except OSError:
        return out
    for n in names:
        if not n.isdigit():
            continue
        d = os.path.join(jobs_dir, n)
        try:
            if os.path.exists(os.path.join(d, jobdir.EXIT_FILE)):
                continue
            meta = jobdir.read_meta(d)
        except Exception:
            continue
        if meta and meta.boot_id == bid and jobdir.proc_alive(meta.pid, meta.pid_start_time):
            out[meta.pid] = int(n)
    return out


def cmd_gpus(a):
    try:
        wanted = [int(x) for x in a.indices.split(",") if x.strip() != ""]
    except ValueError:
        raise AgentError("USAGE", f"bad --indices {a.indices!r}", "use 0,1", 2) from None
    if not wanted:
        raise AgentError("USAGE", "--indices is empty", "use e.g. --indices 0,1", 2)
    smi = shlex.split(a.nvidia_smi)
    gpu_out, gpu_err = _run_smi(
        smi,
        [
            "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
    )
    result = {"boot_id": jobdir.boot_id(), "ts": time.time(), "gpus": []}

    def fail_all(err):
        result["gpus"] = [{"index": i, "ok": False, "error": err, "processes": []} for i in wanted]
        return result

    if gpu_out is None:
        return fail_all(gpu_err)
    app_out, app_err = _run_smi(
        smi, ["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]
    )
    if app_out is None:
        return fail_all("process query failed: " + str(app_err))

    parsed = parse_gpu_rows(gpu_out)
    by_uuid = {g["uuid"]: g["index"] for g in parsed.values() if g["uuid"]}
    procs = {i: [] for i in wanted}
    for uuid, pid, used in parse_app_rows(app_out):
        idx = by_uuid.get(uuid)
        if idx in procs:
            procs[idx].append((pid, used))

    sessions = None
    for i in wanted:
        g = parsed.get(i)
        if g is None:
            result["gpus"].append(
                {"index": i, "ok": False, "error": f"GPU index {i} not found", "processes": []}
            )
            continue
        entry = dict(g)
        entry["ok"] = True
        entry["error"] = None
        if None in (g["total_mib"], g["used_mib"], g["free_mib"]):
            entry["ok"] = False
            entry["error"] = "memory info not available ([N/A])"
            entry["total_mib"] = entry["used_mib"] = entry["free_mib"] = 0
        plist = []
        for pid, used in procs[i]:
            job_id = _proc_job_tag(pid)
            if job_id is None and _same_uid(pid):
                if sessions is None:
                    sessions = _running_job_sessions(a.jobs_dir)
                sid = jobdir.proc_session_id(pid)
                job_id = sessions.get(sid) if sid is not None else None
            plist.append(
                {
                    "pid": pid,
                    "used_mib": used,
                    "start_time": jobdir.proc_start_time(pid),
                    "job_id": job_id,
                }
            )
        entry["processes"] = plist
        result["gpus"].append(entry)
    return result


# --------------------------------------------------------------------------- launch


def _wait_existing(job_dir, job_id, meta_wait, stale_after):
    """The dir already exists. Return a duplicate response, or None if it was stale and
    removed (caller retries mkdir). Raises AgentError if the launch cannot be resolved."""
    deadline = time.monotonic() + meta_wait
    while True:
        meta, ex = _read_job_files(job_dir)
        if meta is not None:
            return {"duplicate": True, "meta": _meta_dict(meta)}
        if ex is not None:
            raise AgentError(
                "LAUNCH_FAILED",
                f"job {job_id} previously failed to launch: {ex.error or 'exited before start'}",
                "no process was created for this job id",
            )
        if not os.path.exists(os.path.join(job_dir, jobdir.SPEC_FILE)):
            try:
                age = time.time() - os.stat(job_dir).st_mtime
            except OSError:
                return None  # vanished; retry mkdir
            if age > stale_after:
                try:
                    os.rmdir(job_dir)  # fails if non-empty: never removes anything real
                    return None
                except OSError:
                    pass
        if time.monotonic() >= deadline:
            raise AgentError(
                "LAUNCH_IN_FLIGHT",
                f"job {job_id}: directory exists but no meta.json yet",
                "launch may still be in progress; poll status, do not relaunch",
            )
        time.sleep(0.05)


HOST_ENV_KEYS = ("HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR", "TZ")


def cmd_launch(a):
    job_id = a.job_id
    if job_id <= 0:
        raise AgentError("USAGE", "--job-id must be positive", "", 2)
    try:
        spec_in = json.loads(sys.stdin.buffer.read() or b"null")
    except ValueError as e:
        raise AgentError("USAGE", f"stdin is not valid JSON: {e}", "send a ShimSpec", 2) from e
    if not isinstance(spec_in, dict):
        raise AgentError("USAGE", "stdin must be a JSON object (ShimSpec)", "", 2)
    if int(spec_in.get("format_version", 1)) > jobdir.FORMAT_VERSION:
        raise AgentError("UNKNOWN_FORMAT", "spec format_version too new", "upgrade the agent")
    cmd = spec_in.get("command")
    if not (isinstance(cmd, list) and cmd and all(isinstance(c, str) for c in cmd)):
        raise AgentError("USAGE", "spec.command must be a non-empty list of strings", "", 2)
    if int(spec_in.get("job_id", job_id)) != job_id:
        raise AgentError("USAGE", "spec.job_id does not match --job-id", "", 2)
    env = {str(k): str(v) for k, v in (spec_in.get("env") or {}).items()}
    # Host-specific basics come from the remote login environment, never from the
    # submitter's machine (PLAN 9.3); the daemon does not send them.
    for k in HOST_ENV_KEYS:
        if k not in env and k in os.environ:
            env[k] = os.environ[k]
    if "PATH" not in env:
        env["PATH"] = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    spec = jobdir.ShimSpec(
        job_id=job_id,
        command=cmd,
        cwd=str(spec_in.get("cwd") or "."),
        env=env,
        gpu_indices=[int(i) for i in spec_in.get("gpu_indices", [])],
        log_max_bytes=int(spec_in.get("log_max_bytes", jobdir.ShimSpec.log_max_bytes)),
    )

    os.makedirs(a.jobs_dir, mode=0o700, exist_ok=True)
    job_dir = _job_dir(a.jobs_dir, job_id)
    for _ in range(3):
        try:
            os.mkdir(job_dir, 0o700)  # atomic: exactly one launcher wins
            break
        except FileExistsError:
            res = _wait_existing(job_dir, job_id, a.meta_wait, a.stale_after)
            if res is not None:
                return res
    else:
        raise AgentError("LAUNCH_IN_FLIGHT", f"job {job_id}: could not claim directory", "retry")
    os.chmod(job_dir, 0o700)

    def abort(code, message, hint, remove):
        if remove:
            shutil.rmtree(job_dir, ignore_errors=True)
        raise AgentError(code, message, hint)

    try:
        jobdir.write_json_atomic(os.path.join(job_dir, jobdir.SPEC_FILE), spec, mode=0o600)
    except OSError as e:
        abort("LAUNCH_FAILED", f"cannot write spec.json: {e}", "check disk space", True)
    if not os.path.isfile(a.shim):
        abort("SHIM_MISSING", f"shim not found: {a.shim}", "run: gpuq remote-install <host>", True)

    with tempfile.TemporaryFile() as errf:
        try:
            p = subprocess.run(
                [sys.executable, a.shim, job_dir],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=errf,
                timeout=SHIM_TIMEOUT_S,
                start_new_session=True,
            )
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = None
        except OSError as e:
            abort("LAUNCH_FAILED", f"cannot run shim: {e}", "check python3", True)
        errf.seek(0)
        err_text = errf.read()[-1000:].decode("utf-8", "replace").strip()

    meta, ex = _read_job_files(job_dir)
    if meta is not None and rc in (0, None):
        return {"duplicate": False, "meta": _meta_dict(meta)}
    if rc is None:
        raise AgentError(
            "LAUNCH_IN_FLIGHT",
            f"job {job_id}: shim did not finish within {SHIM_TIMEOUT_S:.0f}s",
            "poll status; do not relaunch",
        )
    if rc == 0:
        raise AgentError(
            "LAUNCH_FAILED", "shim exited 0 but meta.json is missing", "see the job directory"
        )
    reason = (ex.error if ex is not None and ex.error else None) or err_text or f"shim exit {rc}"
    if ex is None:
        rec = jobdir.ExitRecord(
            job_id=job_id, exit_code=None, signal=None, finished_at=jobdir.now(), error=reason
        )
        jobdir.write_json_atomic(os.path.join(job_dir, jobdir.EXIT_FILE), rec)
    raise AgentError("LAUNCH_FAILED", f"shim failed: {reason}", "no process was created")


# --------------------------------------------------------------------------- status


def compute_status(job_dir):
    if not os.path.isdir(job_dir):
        return {"state": "gone", "reason": "job directory not found (never launched)"}
    try:
        meta, ex = _read_job_files(job_dir)
    except AgentError as e:
        return {"state": "unknown", "reason": f"{e.code}: {e.message}"}
    if ex is not None:
        return {
            "state": "exited",
            "exit_code": ex.exit_code,
            "signal": ex.signal,
            "reason": ex.error,
            "finished_at": ex.finished_at,
        }
    if meta is None:
        return {"state": "unknown", "reason": "meta.json not written (launch in progress?)"}
    if meta.boot_id != jobdir.boot_id():
        return {"state": "gone", "reason": "host rebooted (boot_id changed)"}
    job_alive = jobdir.proc_alive(meta.pid, meta.pid_start_time)
    shim_alive = jobdir.proc_alive(meta.shim_pid, meta.shim_start_time)
    if job_alive or shim_alive:
        return {"state": "running", "job_alive": job_alive, "shim_alive": shim_alive}
    # Both dead: the shim may have just written exit.json between our reads.
    try:
        _, ex = _read_job_files(job_dir)
    except AgentError as e:
        return {"state": "unknown", "reason": f"{e.code}: {e.message}"}
    if ex is not None:
        return {
            "state": "exited",
            "exit_code": ex.exit_code,
            "signal": ex.signal,
            "reason": ex.error,
            "finished_at": ex.finished_at,
        }
    return {
        "state": "gone",
        "reason": "exit code lost (shim and job dead, no exit.json)",
        "exit_code_lost": True,
    }


def cmd_status(a):
    return compute_status(_job_dir(a.jobs_dir, a.job_id))


# --------------------------------------------------------------------------- cancel


def _session_members(meta):
    """Live same-uid processes in the job's session (leader identity verified)."""
    sid = meta.pid
    leader = jobdir.proc_stat_fields(sid)
    if leader is not None and leader[0] != "Z":
        if meta.pid_start_time is not None and int(leader[19]) != meta.pid_start_time:
            return set()  # pid reused by an unrelated process: do not trust the sid
    found = set()
    me = os.getpid()
    for pid in _list_pids():
        if pid <= 1 or pid == me:
            continue
        f = jobdir.proc_stat_fields(pid)
        if f is None or f[0] == "Z" or int(f[3]) != sid or not _same_uid(pid):
            continue
        found.add(pid)
    return found


def _tagged_strays(job_id, meta):
    """Live same-uid processes tagged GPUQ_JOB_ID=<id> that started after the launch."""
    btime = _boot_time_epoch()
    found = set()
    me = os.getpid()
    for pid in _list_pids():
        if pid <= 1 or pid == me:
            continue
        if _proc_job_tag(pid) != job_id or not _is_live(pid):
            continue
        started = _proc_start_epoch(pid, btime)
        if started is None or started < meta.launched_at - 5.0:
            continue  # cannot verify start time: leave it alone
        found.add(pid)
    return found


def _targets(job_id, meta):
    return _session_members(meta) | _tagged_strays(job_id, meta)


def _signal_all(pids, sig):
    n = 0
    for pid in pids:
        if pid <= 1 or pid == os.getpid():
            continue
        try:
            os.kill(pid, sig)
            n += 1
        except (ProcessLookupError, PermissionError):
            pass
    return n


def cmd_cancel(a):
    job_dir = _job_dir(a.jobs_dir, a.job_id)
    if not os.path.isdir(job_dir):
        return {"cancelled": True, "remaining": [], "reason": "job directory not found"}
    meta, _ = _read_job_files(job_dir)
    if meta is None:
        return {
            "cancelled": False,
            "remaining": [],
            "reason": "meta.json missing (launch in progress?); retry",
        }
    if meta.boot_id != jobdir.boot_id():
        return {"cancelled": True, "remaining": [], "reason": "host rebooted; nothing to kill"}
    grace = max(0.0, a.grace)
    targets = _targets(a.job_id, meta)
    termed = _signal_all(targets, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        targets = {p for p in targets if _is_live(p)}
        if not targets:
            break
        time.sleep(0.1)
    # Re-collect: children may have forked after the first scan.
    targets = _targets(a.job_id, meta)
    killed = _signal_all(targets, signal.SIGKILL)
    deadline = time.monotonic() + 3.0
    while targets and time.monotonic() < deadline:
        targets = {p for p in targets if _is_live(p)}
        if targets:
            time.sleep(0.05)
    remaining = sorted(_targets(a.job_id, meta)) if targets else []
    return {
        "cancelled": not remaining,
        "remaining": remaining,
        "signalled_term": termed,
        "signalled_kill": killed,
    }


# --------------------------------------------------------------------------- logs


def _iter_lines_reverse(f, size, block=65536):
    """Yield the lines (bytes, no newline) of a file from last to first."""
    if size == 0:
        return
    f.seek(size - 1)
    if f.read(1) == b"\n":
        size -= 1
    pos = size
    pieces = []  # chunks (latest first) of the line currently being assembled
    while pos > 0:
        step = min(block, pos)
        pos -= step
        f.seek(pos)
        chunk = f.read(step)
        if b"\n" not in chunk:
            pieces.append(chunk)
            continue
        parts = chunk.split(b"\n")
        pieces.append(parts[-1])
        yield b"".join(reversed(pieces))
        yield from reversed(parts[1:-1])
        pieces = [parts[0]]
    yield b"".join(reversed(pieces))


def _count_lines(f, size):
    n = 0
    last = b""
    f.seek(0)
    while True:
        chunk = f.read(1 << 20)
        if not chunk:
            break
        n += chunk.count(b"\n")
        last = chunk[-1:]
    if size > 0 and last != b"\n":
        n += 1
    return n


def clean_line(line, raw, max_chars=MAX_LINE_CHARS):
    """Collapse carriage-return progress output to its final state; cut overlong lines."""
    if raw:
        return line.decode("utf-8", "replace")
    seg = line.rstrip(b"\r")
    i = seg.rfind(b"\r")
    if i >= 0:
        seg = seg[i + 1 :]
    s = seg.decode("utf-8", "replace")
    if len(s) > max_chars:
        s = s[:max_chars] + f"... [{len(s) - max_chars} more chars cut]"
    return s


def cmd_logs(a):
    job_dir = _job_dir(a.jobs_dir, a.job_id)
    if not os.path.isdir(job_dir):
        raise AgentError("JOB_NOT_FOUND", f"job {a.job_id} has no directory on this host", "")
    path = os.path.join(job_dir, a.stream)
    file_truncated = os.path.exists(path + ".truncated")
    matcher = None
    if a.grep:
        try:
            rx = re.compile(a.grep)
            matcher = rx.search
        except re.error:
            needle = a.grep
            matcher = lambda s: needle in s  # noqa: E731
    tail = a.tail if a.tail is not None and a.tail >= 0 else None
    note = None
    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return {"lines": [], "truncated_lines": 0, "file_truncated": file_truncated, "note": None}
    with f:
        size = os.fstat(f.fileno()).st_size
        out = []
        omitted = 0
        if matcher is None:
            for line in _iter_lines_reverse(f, size):
                if tail is not None and len(out) >= tail:
                    break
                out.append(clean_line(line, a.raw, a.max_line_chars))
            if tail is not None:
                omitted = max(0, _count_lines(f, size) - len(out))
        else:
            scanned = 0
            capped = False
            for line in _iter_lines_reverse(f, size):
                scanned += len(line) + 1
                if scanned > GREP_SCAN_CAP_BYTES:
                    capped = True
                    break
                s = clean_line(line, a.raw, a.max_line_chars)
                if matcher(s):
                    if tail is None or len(out) < tail:
                        out.append(s)
                    else:
                        omitted += 1
            if capped:
                note = f"searched only the last {GREP_SCAN_CAP_BYTES // (1024 * 1024)} MiB"
        out.reverse()
    if omitted:
        extra = f"... {omitted:,} earlier lines omitted"
        note = f"{extra}; {note}" if note else extra
    return {
        "lines": out,
        "truncated_lines": omitted,
        "file_truncated": file_truncated,
        "note": note,
    }


# --------------------------------------------------------------------------- cleanup


def cmd_rotate(a):
    """Move a finished run's dir aside before a retry (``jobdir.rotate_job_dir``)."""
    job_dir = _job_dir(a.jobs_dir, a.job_id)
    if not os.path.isdir(job_dir):
        return {"rotated": None}
    st = compute_status(job_dir)
    if st["state"] not in ("exited", "gone"):
        raise AgentError(
            "INVALID_STATE",
            f"job {a.job_id} is {st['state']}; refusing to rotate its directory",
            "wait for the job to finish",
        )
    return {"rotated": jobdir.rotate_job_dir(a.jobs_dir, a.job_id)}


def cmd_cleanup(a):
    if (a.older_than_days is None) == (a.job_id is None):
        raise AgentError(
            "USAGE", "give exactly one of --older-than-days / --job-id", "", exit_status=2
        )
    if a.job_id is not None:
        job_dir = _job_dir(a.jobs_dir, a.job_id)
        if not os.path.isdir(job_dir):
            return {"removed": [], "reason": "job directory not found"}
        st = compute_status(job_dir)
        if st["state"] not in ("exited", "gone"):
            raise AgentError(
                "INVALID_STATE",
                f"job {a.job_id} is {st['state']}; refusing to delete its directory",
                "cancel the job and wait for it to finish first",
            )
        shutil.rmtree(job_dir)
        for old in jobdir.attempt_dirs(a.jobs_dir, a.job_id):
            shutil.rmtree(old, ignore_errors=True)
        return {"removed": [a.job_id]}
    cutoff = time.time() - a.older_than_days * 86400.0
    removed, kept_active = [], 0
    try:
        names = sorted(os.listdir(a.jobs_dir))
    except FileNotFoundError:
        names = []
    # earlier attempts of retried jobs (<jobs_dir>/failed/<id>.a<k>): always finished
    fdir = jobdir.failed_attempts_dir(a.jobs_dir)
    try:
        attempts = sorted(os.listdir(fdir))
    except FileNotFoundError:
        attempts = []
    for n in attempts:
        d = os.path.join(fdir, n)
        if not (os.path.isdir(d) and jobdir.is_attempt_dir_name(n)):
            continue
        try:
            rec = jobdir.read_exit(d)
            finished = rec.finished_at if rec else os.stat(d).st_mtime
        except Exception:
            continue
        if finished < cutoff:
            shutil.rmtree(d, ignore_errors=True)
    for n in names:
        d = os.path.join(a.jobs_dir, n)
        if not os.path.isdir(d):
            continue
        if not n.isdigit():
            continue
        st = compute_status(d)
        if st["state"] == "exited":
            finished = st.get("finished_at")
        elif st["state"] == "gone":
            try:
                finished = os.stat(d).st_mtime
            except OSError:
                continue
        else:
            kept_active += 1  # running / unknown: never removed
            continue
        if finished is not None and finished < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(int(n))
    return {"removed": removed, "kept_active": kept_active}


# --------------------------------------------------------------------------- CLI


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise AgentError("USAGE", message, "see gpuq_agent.py docstring", exit_status=2)


def build_parser():
    p = _Parser(prog="gpuq_agent.py", add_help=False)
    p.add_argument("--jobs-dir", default=DEFAULT_JOBS_DIR)
    p.add_argument("--shim", default=os.path.join(_HERE, "shim.py"))
    p.add_argument("--nvidia-smi", default="nvidia-smi")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    sub.add_parser("version", add_help=False)
    s = sub.add_parser("gpus", add_help=False)
    s.add_argument("--indices", required=True)
    s = sub.add_parser("launch", add_help=False)
    s.add_argument("--job-id", type=int, required=True)
    s.add_argument("--meta-wait", type=float, default=20.0)
    s.add_argument("--stale-after", type=float, default=60.0)
    s = sub.add_parser("status", add_help=False)
    s.add_argument("--job-id", type=int, required=True)
    s = sub.add_parser("cancel", add_help=False)
    s.add_argument("--job-id", type=int, required=True)
    s.add_argument("--grace", type=float, default=10.0)
    s = sub.add_parser("logs", add_help=False)
    s.add_argument("--job-id", type=int, required=True)
    s.add_argument("--stream", choices=["stdout", "stderr"], default="stdout")
    s.add_argument("--tail", type=int, default=50)
    s.add_argument("--grep", default=None)
    s.add_argument("--raw", action="store_true")
    s.add_argument("--max-line-chars", type=int, default=MAX_LINE_CHARS)
    s = sub.add_parser("rotate", add_help=False)
    s.add_argument("--job-id", type=int, required=True)
    s = sub.add_parser("cleanup", add_help=False)
    s.add_argument("--older-than-days", type=float, default=None)
    s.add_argument("--job-id", type=int, default=None)
    return p


_COMMANDS = {
    "version": cmd_version,
    "gpus": cmd_gpus,
    "launch": cmd_launch,
    "status": cmd_status,
    "cancel": cmd_cancel,
    "logs": cmd_logs,
    "cleanup": cmd_cleanup,
    "rotate": cmd_rotate,
}


def _emit(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main(argv=None):
    try:
        a = build_parser().parse_args(argv)
        a.jobs_dir = os.path.expanduser(a.jobs_dir)
        a.shim = os.path.expanduser(a.shim)
        result = _COMMANDS[a.cmd](a)
        out = {"format_version": RESPONSE_FORMAT_VERSION}
        out.update(result)
        _emit(out)
        return 0
    except AgentError as e:
        _emit(
            {
                "format_version": RESPONSE_FORMAT_VERSION,
                "error": {"code": e.code, "message": e.message, "hint": e.hint},
            }
        )
        return e.exit_status
    except Exception as e:  # noqa: BLE001 - last resort: still one JSON object
        _emit(
            {
                "format_version": RESPONSE_FORMAT_VERSION,
                "error": {
                    "code": "INTERNAL",
                    "message": f"{type(e).__name__}: {e}",
                    "hint": "report this agent bug",
                },
            }
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
