"""Error codes, exit codes and the GpuqError exception (PLAN §13A.4).

Every user-facing error carries a stable ``code``, a one-line ``message`` and a ``hint``
telling the agent what to do next. The CLI maps codes to process exit codes.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Any


class ExitCode(IntEnum):
    OK = 0  # success (wait: COMPLETED)
    JOB_FAILED = 1  # wait/run: FAILED / OOM / CANCELLED / DEPENDENCY_FAILED
    TIMEOUT = 2  # wait/run timed out (job keeps running)
    USAGE = 3  # bad option / value / missing `--`
    NOT_FOUND = 4  # unknown job id, profile, host ...
    UNAVAILABLE = 5  # daemon unreachable / internal error


class ErrorCode(StrEnum):
    # usage (exit 3)
    USAGE = "USAGE"
    MISSING_COMMAND = "MISSING_COMMAND"  # submit without `-- COMMAND`
    INVALID_VRAM = "INVALID_VRAM"
    INVALID_DURATION = "INVALID_DURATION"
    VRAM_EXCEEDS_CAPACITY = "VRAM_EXCEEDS_CAPACITY"  # can never fit on any allowed GPU
    TOO_MANY_GPUS = "TOO_MANY_GPUS"  # more GPUs than any single host has
    HOST_NOT_ENABLED = "HOST_NOT_ENABLED"  # --host not allowed for this project
    INVALID_STATE = "INVALID_STATE"  # e.g. retry a RUNNING job
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"  # same key, different spec
    NO_PROFILE = "NO_PROFILE"  # --vram auto without a profile
    # not found (exit 4)
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    UNKNOWN_DEPENDENCY = "UNKNOWN_DEPENDENCY"
    UNKNOWN_HOST = "UNKNOWN_HOST"
    PROFILE_NOT_FOUND = "PROFILE_NOT_FOUND"
    # unavailable / internal (exit 5)
    DAEMON_UNAVAILABLE = "DAEMON_UNAVAILABLE"
    DAEMON_RECOVERING = "DAEMON_RECOVERING"  # accepted reads only; placement paused
    HOST_UNREACHABLE = "HOST_UNREACHABLE"
    GPU_UNAVAILABLE = "GPU_UNAVAILABLE"
    LAUNCH_FAILED = "LAUNCH_FAILED"
    CONFIG_ERROR = "CONFIG_ERROR"
    PROTOCOL_ERROR = "PROTOCOL_ERROR"
    INTERNAL = "INTERNAL"
    # wait/run outcomes (exit 1/2) — used in JSON results, not raised normally
    JOB_FAILED = "JOB_FAILED"
    TIMEOUT = "TIMEOUT"


_EXIT_FOR_CODE: dict[ErrorCode, ExitCode] = {
    ErrorCode.JOB_NOT_FOUND: ExitCode.NOT_FOUND,
    ErrorCode.UNKNOWN_DEPENDENCY: ExitCode.NOT_FOUND,
    ErrorCode.UNKNOWN_HOST: ExitCode.NOT_FOUND,
    ErrorCode.PROFILE_NOT_FOUND: ExitCode.NOT_FOUND,
    ErrorCode.DAEMON_UNAVAILABLE: ExitCode.UNAVAILABLE,
    ErrorCode.DAEMON_RECOVERING: ExitCode.UNAVAILABLE,
    ErrorCode.HOST_UNREACHABLE: ExitCode.UNAVAILABLE,
    ErrorCode.GPU_UNAVAILABLE: ExitCode.UNAVAILABLE,
    ErrorCode.LAUNCH_FAILED: ExitCode.UNAVAILABLE,
    ErrorCode.CONFIG_ERROR: ExitCode.UNAVAILABLE,
    ErrorCode.PROTOCOL_ERROR: ExitCode.UNAVAILABLE,
    ErrorCode.INTERNAL: ExitCode.UNAVAILABLE,
    ErrorCode.JOB_FAILED: ExitCode.JOB_FAILED,
    ErrorCode.TIMEOUT: ExitCode.TIMEOUT,
}


def exit_code_for(code: ErrorCode) -> ExitCode:
    """Exit code for an error code; anything not listed is a usage error (3)."""
    return _EXIT_FOR_CODE.get(code, ExitCode.USAGE)


class GpuqError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.details = details or {}

    @property
    def exit_code(self) -> ExitCode:
        return exit_code_for(self.code)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"code": self.code.value, "message": self.message}
        if self.hint:
            d["hint"] = self.hint
        if self.details:
            d["details"] = self.details
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GpuqError:
        try:
            code = ErrorCode(d.get("code", "INTERNAL"))
        except ValueError:
            code = ErrorCode.INTERNAL
        return cls(code, d.get("message", ""), d.get("hint"), d.get("details"))

    def __repr__(self) -> str:
        return f"GpuqError({self.code.value}, {self.message!r})"
