#!/usr/bin/env python3
"""gpuq job shim. STDLIB ONLY (copied to remote hosts next to ``jobdir.py``).

Usage: ``python3 shim.py <job_dir>``   (contract: ``gpuq.contracts.jobdir``)

Detach sequence
---------------
::

    invoker (this process, short-lived)
      |-- pipe(r, w); fork -> child1
      |        child1: setsid(); fork -> daemon; child1 _exit(0)
      |        daemon (not a session leader; reparented to init):
      |            stdin <- /dev/null, stdout/stderr -> <job_dir>/shim.log, close other fds
      |            Popen(job, start_new_session=True)   # job is session leader, sid == pid
      |                stdout/stderr = <job_dir>/stdout|stderr opened O_APPEND (no pipes!)
      |            write meta.json (atomic), report "OK" on pipe w, close w
      |            wait for job (+ periodic log-size cap), write exit.json (atomic)
      `-- waitpid(child1); read result from r (<= 30 s); exit 0 on OK, else 1 + stderr line

Killing the invoker, its parent, or its session never touches the daemon (own session
after ``setsid``) or the job (own session again). ``killpg(job_sid)`` kills the job tree
but never the shim.

Log size cap
------------
While waiting, every ``GPUQ_SHIM_CHECK_INTERVAL`` seconds (default 3) and once more when
the job ends, each of stdout/stderr is checked. If larger than ``spec.log_max_bytes`` the
file keeps its last ``log_max_bytes // 2`` bytes (start aligned to a line boundary when
possible), is rewritten *in place* (the job keeps its fd; O_APPEND makes it continue at the
new end), and a marker ``<stream>.truncated`` is created (content: total dropped bytes).
Race: bytes the job appends in the few microseconds between the final size check and the
``ftruncate`` are lost; everything appended earlier during the copy is carried over.
"""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time

try:
    from gpuq.contracts import jobdir
except ImportError:  # standalone copy on a remote host: ``jobdir.py`` sits next to us
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import jobdir  # type: ignore[no-redef]

# GPU-selection variables never inherited by jobs (PLAN section 2.2). CUDA_* ones are
# re-set below; the others are stripped so users cannot sneak in another mechanism.
GPU_SELECTION_VARS = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    }
)

SHIM_LOG = "shim.log"
TRUNC_SUFFIX = ".truncated"
INVOKER_TIMEOUT_S = 300.0
_COPY_CHUNK = 1 << 20


# --------------------------------------------------------------------------- log cap


def _marker_dropped(marker: str) -> int:
    try:
        with open(marker, encoding="ascii") as f:
            return int(f.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def cap_log(path: str, max_bytes: int) -> bool:
    """Keep the tail half of ``path`` if it exceeds ``max_bytes``. True if truncated."""
    if max_bytes <= 0:
        return False
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return False
    try:
        size = os.fstat(fd).st_size
        if size <= max_bytes:
            return False
        keep = max(1, max_bytes // 2)
        src = size - keep
        head = os.pread(fd, 4096, src)  # align to a line start if there is one nearby
        nl = head.find(b"\n")
        if 0 <= nl < len(head) - 1:
            src += nl + 1
        dst = 0
        dropped = src
        end = size
        while True:
            while src < end:
                data = os.pread(fd, min(_COPY_CHUNK, end - src), src)
                if not data:
                    break
                os.pwrite(fd, data, dst)
                src += len(data)
                dst += len(data)
            new_end = os.fstat(fd).st_size  # job may have appended meanwhile: carry over
            if new_end <= end:
                break
            end = new_end
        marker = path + TRUNC_SUFFIX
        with open(marker, "w", encoding="ascii") as mf:
            mf.write(str(_marker_dropped(marker) + dropped))
        os.ftruncate(fd, dst)
        return True
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- daemon


def _build_env(spec) -> dict:
    env = {k: v for k, v in spec.env.items() if k not in GPU_SELECTION_VARS}
    env[jobdir.JOB_ID_ENV] = str(spec.job_id)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(int(i)) for i in spec.gpu_indices)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _open_log(job_dir: str, name: str) -> int:
    return os.open(os.path.join(job_dir, name), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)


def _write_exit(job_dir: str, job_id: int, exit_code, sig, error=None) -> None:
    rec = jobdir.ExitRecord(
        job_id=job_id,
        exit_code=exit_code,
        signal=sig,
        finished_at=jobdir.now(),
        error=error,
    )
    jobdir.write_json_atomic(os.path.join(job_dir, jobdir.EXIT_FILE), rec)


def _report(w: int, text: str) -> None:
    try:
        os.write(w, (text.replace("\n", " ") + "\n").encode("utf-8", "replace"))
    except OSError:
        pass
    try:
        os.close(w)
    except OSError:
        pass


def _daemon(job_dir: str, spec, w: int) -> None:
    """Runs in the detached grandchild. Never returns (``os._exit``)."""
    code = 0
    try:
        # stdin /dev/null; stdout/stderr -> shim.log; drop every other inherited fd.
        null = os.open(os.devnull, os.O_RDWR)
        os.dup2(null, 0)
        log = _open_log(job_dir, SHIM_LOG)
        os.dup2(log, 1)
        os.dup2(log, 2)
        os.closerange(3, w)
        os.closerange(w + 1, 1 << 16)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        os.environ.pop(jobdir.JOB_ID_ENV, None)  # never tag the shim itself
        try:
            os.chdir(job_dir)
        except OSError:
            pass
        try:
            interval = max(0.05, float(os.environ.get("GPUQ_SHIM_CHECK_INTERVAL", "3")))
        except ValueError:
            interval = 3.0

        out_fd = _open_log(job_dir, jobdir.STDOUT_FILE)
        err_fd = _open_log(job_dir, jobdir.STDERR_FILE)
        try:
            proc = subprocess.Popen(
                list(spec.command),
                cwd=spec.cwd,
                env=_build_env(spec),
                stdin=subprocess.DEVNULL,
                stdout=out_fd,
                stderr=err_fd,
                close_fds=True,
                start_new_session=True,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            msg = f"could not start job: {e}"
            _write_exit(job_dir, spec.job_id, None, None, error=msg)
            _report(w, "ERR " + msg)
            code = 1
            return
        finally:
            os.close(out_fd)
            os.close(err_fd)

        meta = jobdir.JobMeta(
            job_id=spec.job_id,
            pid=proc.pid,
            pid_start_time=jobdir.proc_start_time(proc.pid),
            shim_pid=os.getpid(),
            shim_start_time=jobdir.proc_start_time(os.getpid()),
            boot_id=jobdir.boot_id(),
            launched_at=jobdir.now(),
            gpu_indices=[int(i) for i in spec.gpu_indices],
        )
        jobdir.write_json_atomic(os.path.join(job_dir, jobdir.META_FILE), meta)
        _report(w, "OK")

        out_path = os.path.join(job_dir, jobdir.STDOUT_FILE)
        err_path = os.path.join(job_dir, jobdir.STDERR_FILE)
        while True:
            try:
                rc = proc.wait(timeout=interval)
                break
            except subprocess.TimeoutExpired:
                cap_log(out_path, spec.log_max_bytes)
                cap_log(err_path, spec.log_max_bytes)
        cap_log(out_path, spec.log_max_bytes)
        cap_log(err_path, spec.log_max_bytes)
        if rc < 0:
            _write_exit(job_dir, spec.job_id, None, -rc)
        else:
            _write_exit(job_dir, spec.job_id, rc, None)
    except BaseException as e:  # noqa: BLE001 - last resort: report and die
        code = 1
        _report(w, f"ERR shim crashed: {type(e).__name__}: {e}")
        try:
            sys.stderr.write(f"shim crashed: {type(e).__name__}: {e}\n")
        except OSError:
            pass
    finally:
        os._exit(code)


# --------------------------------------------------------------------------- invoker


def _fail(job_dir: str, spec, msg: str) -> int:
    if spec is not None:
        try:
            _write_exit(job_dir, spec.job_id, None, None, error=msg)
        except OSError:
            pass
    print(f"gpuq-shim: {msg}", file=sys.stderr)
    return 1


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: shim.py <job_dir>", file=sys.stderr)
        return 2
    job_dir = os.path.abspath(argv[1])
    try:
        spec = jobdir.read_spec(job_dir)
    except jobdir.UnknownFormatVersion as e:
        return _fail(job_dir, None, f"unsupported spec format: {e}")
    except (OSError, ValueError, TypeError) as e:
        return _fail(job_dir, None, f"cannot read spec.json: {e}")
    if spec is None:
        return _fail(job_dir, None, "spec.json not found")
    if not spec.command:
        return _fail(job_dir, spec, "empty command")
    if os.path.exists(os.path.join(job_dir, jobdir.META_FILE)):
        return 0  # already launched: idempotent

    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child1
        try:
            os.close(r)
            os.setsid()
            if os.fork() == 0:
                _daemon(job_dir, spec, w)  # never returns
        finally:
            os._exit(0)
    os.close(w)
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    deadline = time.monotonic() + INVOKER_TIMEOUT_S
    buf = b""
    while b"\n" not in buf:
        left = deadline - time.monotonic()
        if left <= 0:
            return _fail(job_dir, spec, "timed out waiting for the shim to start the job")
        ready, _, _ = select.select([r], [], [], left)
        if not ready:
            continue
        chunk = os.read(r, 4096)
        if not chunk:
            break
        buf += chunk
    os.close(r)
    text = buf.decode("utf-8", "replace").strip()
    if text == "OK":
        return 0
    if text.startswith("ERR "):
        print(f"gpuq-shim: {text[4:]}", file=sys.stderr)
        return 1
    return _fail(job_dir, spec, "shim died before starting the job (see shim.log)")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
