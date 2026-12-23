"""Local ``Executor``: launches jobs through the shim and tracks them via ``/proc``.

Job directories live at ``<jobs_dir>/<job_id>/`` (layout: ``gpuq.contracts.jobdir``).
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from gpuq.contracts import jobdir
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import (
    ExecStatus,
    GpuRef,
    Job,
    LaunchResult,
    LogChunk,
    ProcInfo,
)
from gpuq.contracts.protocols import LogStream
from gpuq.executor import logs, process
from gpuq.executor.envpolicy import build_launch_env

SHIM_PATH = Path(__file__).with_name("shim.py")
LAUNCH_TIMEOUT_S = 310.0  # shim waits up to INVOKER_TIMEOUT_S (300 s) for the job to start
_POLL_S = 0.05

_KNOWN_ERRORS = (OSError, ValueError, TypeError, KeyError)


class LocalExecutor:
    def __init__(
        self,
        jobs_dir: str | Path,
        log_max_bytes: int = 200 * 1024 * 1024,
        host: str = "local",
        python: str = sys.executable,
    ) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.log_max_bytes = log_max_bytes
        self.host = host
        self.python = python
        # job dir name -> (sid, leader start_time, job_id) for session attribution
        self._session_cache: dict[str, tuple[int, int | None, int]] = {}

    # ------------------------------------------------------------------ paths

    def _dir(self, job_id: int) -> str:
        return str(self.jobs_dir / str(int(job_id)))

    # ------------------------------------------------------------------ launch

    def launch(self, job: Job, gpus: Sequence[GpuRef], env: dict[str, str]) -> LaunchResult:
        jd = self._dir(job.id)
        try:
            existing = jobdir.read_meta(jd)
        except jobdir.UnknownFormatVersion as e:
            raise GpuqError(
                ErrorCode.LAUNCH_FAILED,
                f"job {job.id} already has a job dir written by a newer gpuq: {e}",
                "upgrade gpuq on this host",
            ) from e
        except _KNOWN_ERRORS:
            existing = None
        if existing is not None:
            return self._result(existing)

        try:
            os.makedirs(self.jobs_dir, mode=0o700, exist_ok=True)
            os.makedirs(jd, mode=0o700, exist_ok=True)
            os.chmod(jd, 0o700)
            for stale in (jobdir.EXIT_FILE, jobdir.STDOUT_FILE, jobdir.STDERR_FILE):
                # leftovers of an earlier launch that never produced a process
                for suffix in ("", ".truncated"):
                    try:
                        os.unlink(os.path.join(jd, stale + suffix))
                    except FileNotFoundError:
                        pass
            spec = jobdir.ShimSpec(
                job_id=job.id,
                command=list(job.spec.command),
                cwd=job.spec.cwd,
                env=build_launch_env(env, job.id, [g.index for g in gpus]),
                gpu_indices=[g.index for g in gpus],
                log_max_bytes=self.log_max_bytes,
            )
            jobdir.write_json_atomic(os.path.join(jd, jobdir.SPEC_FILE), spec, mode=0o600)
        except OSError as e:
            raise GpuqError(
                ErrorCode.LAUNCH_FAILED,
                f"cannot prepare job dir {jd}: {e}",
                "check the jobs directory exists and is writable",
            ) from e

        shim_env = {k: v for k, v in os.environ.items() if k != jobdir.JOB_ID_ENV}
        try:
            cp = subprocess.run(
                [self.python, str(SHIM_PATH), jd],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=LAUNCH_TIMEOUT_S,
                env=shim_env,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise GpuqError(
                ErrorCode.LAUNCH_FAILED,
                f"shim did not start for job {job.id}: {type(e).__name__}",
                f"inspect {jd}/shim.log",
            ) from e

        try:
            meta = jobdir.read_meta(jd)
            rec = jobdir.read_exit(jd)
        except (jobdir.UnknownFormatVersion, *_KNOWN_ERRORS):
            meta, rec = None, None
        if cp.returncode != 0 or meta is None:
            detail = (rec.error if rec and rec.error else None) or (
                cp.stderr.decode("utf-8", "replace").strip().splitlines() or ["unknown error"]
            )[-1]
            raise GpuqError(
                ErrorCode.LAUNCH_FAILED,
                f"job {job.id} was not started: {detail}",
                "check that the command exists and the working directory is accessible "
                f"(details: {jd}/exit.json)",
            )
        return self._result(meta)

    @staticmethod
    def _result(meta: jobdir.JobMeta) -> LaunchResult:
        return LaunchResult(
            pid=meta.pid,
            start_time=meta.pid_start_time,
            boot_id=meta.boot_id,
            launched_at=meta.launched_at,
        )

    # ------------------------------------------------------------------ status

    def status(self, job_id: int) -> ExecStatus:
        jd = self._dir(job_id)
        if not os.path.isdir(jd):
            return ExecStatus("gone", reason="never launched (no job directory)")
        try:
            rec = jobdir.read_exit(jd)
            meta = jobdir.read_meta(jd) if rec is None else None
        except jobdir.UnknownFormatVersion as e:
            return ExecStatus("unknown", reason=f"newer file format: {e}")
        except _KNOWN_ERRORS as e:
            return ExecStatus("unknown", reason=f"unreadable job files: {type(e).__name__}")
        if rec is not None:
            return ExecStatus("exited", rec.exit_code, rec.signal, rec.error, rec.finished_at)
        if meta is None:
            return ExecStatus("unknown", reason="no meta.json yet (launch in progress or failed)")
        try:
            current_boot = jobdir.boot_id()
        except OSError:
            return ExecStatus("unknown", reason="cannot read boot_id")
        if meta.boot_id != current_boot:
            return ExecStatus("gone", reason="host rebooted")

        if self._alive(meta):
            return ExecStatus("running")
        # The shim may have just finished: exit.json is written before the shim exits.
        try:
            rec = jobdir.read_exit(jd)
        except jobdir.UnknownFormatVersion as e:
            return ExecStatus("unknown", reason=f"newer file format: {e}")
        except _KNOWN_ERRORS:
            rec = None
        if rec is not None:
            return ExecStatus("exited", rec.exit_code, rec.signal, rec.error, rec.finished_at)
        if process.find_job_processes(job_id, meta.pid_start_time, sid=meta.pid):
            return ExecStatus("running", reason="shim died; job processes still alive")
        return ExecStatus("gone", reason="shim died; exit code lost")

    @staticmethod
    def _alive(meta: jobdir.JobMeta) -> bool:
        return jobdir.proc_alive(meta.shim_pid, meta.shim_start_time) or jobdir.proc_alive(
            meta.pid, meta.pid_start_time
        )

    # ------------------------------------------------------------------ cancel

    def cancel(self, job_id: int, grace_s: float = 10.0) -> bool:
        jd = self._dir(job_id)
        try:
            meta = jobdir.read_meta(jd)
        except (jobdir.UnknownFormatVersion, *_KNOWN_ERRORS):
            return True  # cannot verify anything -> never signal blindly
        if meta is None:
            return True
        try:
            if meta.boot_id != jobdir.boot_id():
                return True  # rebooted: nothing of this job can be alive
        except OSError:
            return True

        sid = meta.pid
        floor = meta.pid_start_time

        def members() -> list[int]:
            return process.find_job_processes(job_id, floor, sid=sid)

        # 1. SIGTERM: the whole job group, plus tagged/session stragglers outside it.
        group_hit = process.kill_group(sid, signal.SIGTERM, floor)
        for pid in members():
            if group_hit and process.proc_pgid(pid) == sid:
                continue
            process.signal_process(pid, signal.SIGTERM, floor)
        if not self._wait_gone(members, grace_s):
            # 2. SIGKILL until nothing is left (processes may fork while dying).
            deadline = time.monotonic() + 5.0
            while True:
                process.kill_group(sid, signal.SIGKILL, floor)
                left = members()
                for pid in left:
                    process.signal_process(pid, signal.SIGKILL, floor)
                if not left or time.monotonic() >= deadline:
                    break
                time.sleep(_POLL_S)
            self._wait_gone(members, 2.0)
        remaining = members()
        # Let the shim record exit.json so status() reports 'exited' right away.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if os.path.exists(os.path.join(jd, jobdir.EXIT_FILE)) or not jobdir.proc_alive(
                meta.shim_pid, meta.shim_start_time
            ):
                break
            time.sleep(_POLL_S)
        return not remaining

    @staticmethod
    def _wait_gone(members, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if not members():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(_POLL_S)

    # ------------------------------------------------------------------ logs / attribution

    def read_logs(
        self,
        job_id: int,
        stream: LogStream = "stdout",
        tail: int | None = 50,
        grep: str | None = None,
        raw: bool = False,
    ) -> LogChunk:
        jd = self._dir(job_id)
        if not os.path.isdir(jd):
            raise GpuqError(
                ErrorCode.JOB_NOT_FOUND,
                f"no job directory for job {job_id} on host {self.host}",
                "the job may have been cleaned up",
            )
        name = jobdir.STDERR_FILE if stream == "stderr" else jobdir.STDOUT_FILE
        return logs.read_log(
            os.path.join(jd, name), tail=tail, grep=grep, raw=raw, job_id=job_id, stream=stream
        )

    def _session_jobs(self) -> dict[int, int]:
        """sid -> job_id for jobs of this boot that have no exit record yet."""
        try:
            names = os.listdir(self.jobs_dir)
            boot = jobdir.boot_id()
        except OSError:
            return {}
        result: dict[int, int] = {}
        live = set()
        for name in names:
            if not name.isdigit():
                continue
            live.add(name)
            jd = os.path.join(self.jobs_dir, name)
            if os.path.exists(os.path.join(jd, jobdir.EXIT_FILE)):
                continue  # finished: pid/sid may be reused by unrelated processes
            entry = self._session_cache.get(name)
            if entry is None:
                try:
                    meta = jobdir.read_meta(jd)
                except (jobdir.UnknownFormatVersion, *_KNOWN_ERRORS):
                    continue
                if meta is None or meta.boot_id != boot:
                    continue
                entry = (meta.pid, meta.pid_start_time, meta.job_id)
                self._session_cache[name] = entry
            result[entry[0]] = entry[2]
        for name in list(self._session_cache):
            if name not in live:
                del self._session_cache[name]
        return result

    def attribute_processes(self, procs: Sequence[ProcInfo]) -> list[ProcInfo]:
        sessions = self._session_jobs()
        out = []
        for p in procs:
            jid = process.attribute_pid(p.pid, p.start_time, sessions)
            out.append(dataclasses.replace(p, job_id=jid))
        return out

    # ------------------------------------------------------------------ cleanup

    def cleanup(self, job_id: int) -> None:
        jd = self._dir(job_id)
        if not os.path.isdir(jd):
            return
        st = self.status(job_id)
        if st.state == "running":
            raise GpuqError(
                ErrorCode.INVALID_STATE,
                f"job {job_id} is still running; refusing to delete its directory",
                f"run `gpuq cancel {job_id}` first",
            )
        shutil.rmtree(jd, ignore_errors=True)
        for old in jobdir.attempt_dirs(str(self.jobs_dir), job_id):
            shutil.rmtree(old, ignore_errors=True)
        self._session_cache.pop(str(int(job_id)), None)

    def rotate(self, job_id: int) -> str | None:
        """Move a finished run's directory aside before a retry (see ``jobdir.rotate_job_dir``).
        Refuses while the job may still be running."""
        if not os.path.isdir(self._dir(job_id)):
            return None
        st = self.status(job_id)
        if st.state in ("running", "unknown"):
            raise GpuqError(
                ErrorCode.INVALID_STATE,
                f"job {job_id} is {st.state}; refusing to rotate its directory",
                f"wait for job {job_id} to finish",
            )
        self._session_cache.pop(str(int(job_id)), None)
        return jobdir.rotate_job_dir(str(self.jobs_dir), job_id)
