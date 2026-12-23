"""Remote executor: drives ``gpuq_agent.py`` on a host over a ``Transport`` (SSH in production).

Safety rules (PLAN §7.6, §15.5):

* A transport failure is never evidence that a job ended: ``status`` returns ``unknown``
  so the reservation is kept.
* ``launch`` is idempotent on the agent side (atomic mkdir), so one retry after a
  transport failure is safe.
* The job environment (secrets!) only travels on stdin, never in argv, never logged.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Protocol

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

DEFAULT_AGENT_PATH = "~/.local/share/gpuq/agent/gpuq_agent.py"

SSH_OPTIONS: tuple[str, ...] = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=5",
    "-o",
    "ControlMaster=auto",
    "-o",
    "ControlPath=~/.ssh/gpuq-%r@%h:%p",
    "-o",
    "ControlPersist=10m",
)

LAUNCH_TIMEOUT_S = 340.0
STATUS_TIMEOUT_S = 20.0
LOGS_TIMEOUT_S = 40.0
CLEANUP_TIMEOUT_S = 60.0
SSH_FAILURE_RC = 255


class TransportError(Exception):
    """The command could not be run/finished (connect failure, timeout, ssh missing)."""


class Transport(Protocol):
    def run(
        self, argv: list[str], stdin: bytes | None, timeout_s: float
    ) -> tuple[int, bytes, bytes]:
        """Run ``argv`` on the target host. Raises ``TransportError`` if the command could
        not be run or timed out. Returns ``(returncode, stdout, stderr)`` otherwise."""
        ...


def _remote_quote(arg: str) -> str:
    """shlex-quote for the remote shell, keeping a leading ``~/`` expandable."""
    if arg == "~":
        return "~"
    if arg.startswith("~/"):
        return "~/" + shlex.quote(arg[2:])
    return shlex.quote(arg)


class SshTransport:
    def __init__(self, hostname: str) -> None:
        self.hostname = hostname

    def build_argv(self, argv: Sequence[str]) -> list[str]:
        remote_cmd = " ".join(_remote_quote(a) for a in argv)
        return ["ssh", *SSH_OPTIONS, self.hostname, remote_cmd]

    def run(
        self, argv: list[str], stdin: bytes | None, timeout_s: float
    ) -> tuple[int, bytes, bytes]:
        cmd = self.build_argv(argv)
        try:
            p = subprocess.run(
                cmd,
                input=stdin if stdin is not None else b"",
                capture_output=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as e:
            raise TransportError(f"ssh to {self.hostname} timed out after {timeout_s:.0f}s") from e
        except OSError as e:
            raise TransportError(f"cannot run ssh: {e}") from e
        if p.returncode == SSH_FAILURE_RC:
            detail = p.stderr.decode("utf-8", "replace").strip().splitlines()
            raise TransportError(
                f"ssh to {self.hostname} failed: {detail[-1] if detail else 'exit 255'}"
            )
        return p.returncode, p.stdout, p.stderr


class AgentCallError(Exception):
    """The agent answered with an error object."""

    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


class AgentClient:
    """Runs one agent command and decodes its single JSON response."""

    def __init__(
        self,
        transport: Transport,
        agent_path: str = DEFAULT_AGENT_PATH,
        jobs_dir: str | None = None,
    ) -> None:
        self.transport = transport
        self.agent_path = agent_path
        self.jobs_dir = jobs_dir

    def argv(self, *args: str) -> list[str]:
        base = ["python3", self.agent_path]
        if self.jobs_dir:
            base += ["--jobs-dir", self.jobs_dir]
        return base + list(args)

    def call(
        self, *args: str, stdin: bytes | None = None, timeout_s: float = STATUS_TIMEOUT_S
    ) -> dict[str, Any]:
        """Raises ``TransportError`` (outcome unknown) or ``AgentCallError``."""
        rc, out, err = self.transport.run(self.argv(*args), stdin, timeout_s)
        text = out.decode("utf-8", "replace").strip()
        try:
            data = json.loads(text.splitlines()[-1]) if text else None
        except ValueError:
            data = None
        if not isinstance(data, dict):
            tail = err.decode("utf-8", "replace").strip().splitlines()
            raise TransportError(
                f"agent returned no JSON (exit {rc}): {tail[-1] if tail else text[:200] or 'empty'}"
            )
        if int(data.get("format_version", 1)) > jobdir.FORMAT_VERSION:
            raise TransportError(f"agent format_version {data.get('format_version')} is too new")
        error = data.get("error")
        if error:
            raise AgentCallError(
                str(error.get("code", "INTERNAL")),
                str(error.get("message", "")),
                str(error.get("hint", "")),
            )
        if rc != 0:
            raise TransportError(f"agent exit {rc} without error object")
        return data


class RemoteExecutor:
    """``Executor`` for an SSH host (see ``gpuq.contracts.protocols.Executor``)."""

    def __init__(
        self,
        host: str,
        hostname: str,
        agent_path: str = DEFAULT_AGENT_PATH,
        transport: Transport | None = None,
        jobs_dir: str | None = None,
        log_max_bytes: int | None = None,
    ) -> None:
        self.host = host
        self.hostname = hostname
        self.agent_path = agent_path
        self.log_max_bytes = log_max_bytes
        self.client = AgentClient(transport or SshTransport(hostname), agent_path, jobs_dir)

    # ------------------------------------------------------------------ launch

    def launch(self, job: Job, gpus: Sequence[GpuRef], env: dict[str, str]) -> LaunchResult:
        spec = jobdir.ShimSpec(
            job_id=job.id,
            command=list(job.spec.command),
            cwd=job.spec.cwd,
            env=dict(env),
            gpu_indices=[g.index for g in gpus],
        )
        if self.log_max_bytes is not None:
            spec.log_max_bytes = self.log_max_bytes
        payload = json.dumps(asdict(spec)).encode()  # contains secrets: stdin only
        last: TransportError | None = None
        for _attempt in range(2):  # agent launch is idempotent: one retry is safe
            try:
                data = self.client.call(
                    "launch",
                    "--job-id",
                    str(job.id),
                    stdin=payload,
                    timeout_s=LAUNCH_TIMEOUT_S,
                )
            except TransportError as e:
                last = e
                continue
            except AgentCallError as e:
                if e.code == "LAUNCH_IN_FLIGHT" or e.code == "UNKNOWN_FORMAT":
                    last = TransportError(f"{e.code}: {e.message}")
                    break  # state unknown; a blind retry will not help
                raise GpuqError(
                    ErrorCode.LAUNCH_FAILED,
                    f"launch of job {job.id} on {self.host} failed: {e.message}",
                    e.hint or None,
                ) from e
            return self._launch_result(data)
        raise GpuqError(
            ErrorCode.HOST_UNREACHABLE,
            f"cannot confirm launch of job {job.id} on {self.host}: {last}",
            "job state is uncertain; reservation is kept and the daemon re-checks the host",
        )

    @staticmethod
    def _launch_result(data: dict[str, Any]) -> LaunchResult:
        meta = data["meta"]
        return LaunchResult(
            pid=int(meta["pid"]),
            start_time=meta.get("pid_start_time"),
            boot_id=str(meta["boot_id"]),
            launched_at=float(meta["launched_at"]),
        )

    # ------------------------------------------------------------------ status

    def status(self, job_id: int) -> ExecStatus:
        try:
            d = self.client.call("status", "--job-id", str(job_id), timeout_s=STATUS_TIMEOUT_S)
        except TransportError as e:
            return ExecStatus("unknown", reason=f"host unreachable: {e}")
        except AgentCallError as e:
            return ExecStatus("unknown", reason=f"agent error {e.code}: {e.message}")
        state = d.get("state")
        if state not in ("running", "exited", "gone", "unknown"):
            return ExecStatus("unknown", reason=f"unrecognised agent state {state!r}")
        return ExecStatus(
            state,
            exit_code=d.get("exit_code"),
            signal=d.get("signal"),
            reason=d.get("reason"),
            finished_at=d.get("finished_at")
            if isinstance(d.get("finished_at"), int | float)
            else None,
        )

    # ------------------------------------------------------------------ cancel

    def cancel(self, job_id: int, grace_s: float = 10.0) -> bool:
        try:
            d = self.client.call(
                "cancel",
                "--job-id",
                str(job_id),
                "--grace",
                str(grace_s),
                timeout_s=grace_s + 30.0,
            )
        except TransportError as e:
            raise GpuqError(
                ErrorCode.HOST_UNREACHABLE,
                f"cannot cancel job {job_id} on {self.host}: {e}",
                "retry later; the job may still be running",
            ) from e
        except AgentCallError as e:
            raise GpuqError(
                ErrorCode.INTERNAL, f"cancel failed: {e.message}", e.hint or None
            ) from e
        return bool(d.get("cancelled"))

    # ------------------------------------------------------------------ logs

    def read_logs(
        self,
        job_id: int,
        stream: LogStream = "stdout",
        tail: int | None = 50,
        grep: str | None = None,
        raw: bool = False,
    ) -> LogChunk:
        args = ["logs", "--job-id", str(job_id), "--stream", stream]
        args.append(f"--tail={-1 if tail is None else tail}")
        if grep:
            args.append(f"--grep={grep}")
        if raw:
            args.append("--raw")
        try:
            d = self.client.call(*args, timeout_s=LOGS_TIMEOUT_S)
        except TransportError as e:
            raise GpuqError(
                ErrorCode.HOST_UNREACHABLE,
                f"cannot read logs of job {job_id} on {self.host}: {e}",
                "retry later",
            ) from e
        except AgentCallError as e:
            code = ErrorCode.JOB_NOT_FOUND if e.code == "JOB_NOT_FOUND" else ErrorCode.INTERNAL
            raise GpuqError(code, e.message, e.hint or None) from e
        return LogChunk(
            lines=tuple(d.get("lines", [])),
            truncated_lines=int(d.get("truncated_lines", 0)),
            file_truncated=bool(d.get("file_truncated", False)),
            note=d.get("note"),
        )

    # ------------------------------------------------------------------ misc

    def attribute_processes(self, procs: Sequence[ProcInfo]) -> list[ProcInfo]:
        """The remote agent already fills ``job_id`` (env tag, then session id)."""
        return list(procs)

    def cleanup(self, job_id: int) -> None:
        try:
            self.client.call("cleanup", "--job-id", str(job_id), timeout_s=CLEANUP_TIMEOUT_S)
        except TransportError as e:
            raise GpuqError(
                ErrorCode.HOST_UNREACHABLE, f"cannot clean up job {job_id}: {e}", "retry later"
            ) from e
        except AgentCallError as e:
            raise GpuqError(ErrorCode.INVALID_STATE, e.message, e.hint or None) from e

    def rotate(self, job_id: int) -> str | None:
        """Move a finished run's directory aside before a retry (agent ``rotate``)."""
        try:
            d = self.client.call("rotate", "--job-id", str(job_id), timeout_s=CLEANUP_TIMEOUT_S)
        except TransportError as e:
            raise GpuqError(
                ErrorCode.HOST_UNREACHABLE, f"cannot rotate job {job_id}: {e}", "retry later"
            ) from e
        except AgentCallError as e:
            raise GpuqError(ErrorCode.INVALID_STATE, e.message, e.hint or None) from e
        return d.get("rotated")

    def cleanup_older_than(self, days: float) -> list[int]:
        """Remove finished job directories older than ``days`` (daily retention, PLAN §14)."""
        try:
            d = self.client.call(
                "cleanup", "--older-than-days", str(days), timeout_s=CLEANUP_TIMEOUT_S
            )
        except TransportError as e:
            raise GpuqError(
                ErrorCode.HOST_UNREACHABLE, f"cannot clean up on {self.host}: {e}", "retry later"
            ) from e
        except AgentCallError as e:
            raise GpuqError(ErrorCode.INTERNAL, e.message, e.hint or None) from e
        return [int(i) for i in d.get("removed", [])]

    def agent_version(self) -> dict[str, Any]:
        """``gpuq-agent version`` (for ``gpuq doctor``); raises ``GpuqError`` on failure."""
        try:
            return self.client.call("version")
        except (TransportError, AgentCallError) as e:
            raise GpuqError(
                ErrorCode.HOST_UNREACHABLE,
                f"agent on {self.host} not usable: {e}",
                "run: gpuq remote-install <host>",
            ) from e
