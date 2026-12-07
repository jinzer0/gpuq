"""Output helpers: stdout/stderr writers, JSON conventions, error rendering (PLAN §13A.1b/3/4).

JSON conventions
----------------
* ``--json`` (or env ``GPUQ_OUTPUT=json``) prints only JSON on stdout: the IPC ``data`` object
  plus ``"schema_version"``. Errors become ``{"error": {code, message, hint}, "schema_version"}``.
* Human-readable siblings are added (never replacing the exact value):
  - any numeric key containing ``_mib`` gets ``<prefix>_h`` where ``<prefix>`` is the key up to
    ``_mib`` (``reserved_mib_per_gpu`` -> ``reserved_h: "45.0G"``, ``free_mib`` -> ``free_h``).
  - any numeric key ending in ``_s`` gets ``<prefix>_h`` as a duration (``waiting_s`` ->
    ``waiting_h: "2h13m"``).
  An existing key is never overwritten. Timestamps stay ISO 8601 UTC strings.
* Streams (``logs -f``, ``status --watch``, ``wait --progress``) are NDJSON: one object per line.
* Text output never contains ANSI escapes (only the live ``status --watch`` TTY view uses color).
"""

# ruff: noqa: E501 - user-facing text lines are kept on one line each

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from typing import Any

from gpuq import SCHEMA_VERSION
from gpuq.contracts.errors import ErrorCode, ExitCode, GpuqError
from gpuq.contracts.units import format_duration, format_mib

DEFAULT_HINTS: dict[ErrorCode, str] = {
    ErrorCode.USAGE: "run: gpuq help <command>",
    ErrorCode.MISSING_COMMAND: "put the command after --, e.g.: gpuq submit --vram 40G -- python train.py",
    ErrorCode.INVALID_VRAM: "use a number with a unit suffix, e.g. 40G, 512M (G = GiB)",
    ErrorCode.INVALID_DURATION: "use a unit suffix, e.g. 90s, 30m, 6h, 1h30m",
    ErrorCode.VRAM_EXCEEDS_CAPACITY: "lower --vram or --gpus; see GPU sizes with: gpuq status",
    ErrorCode.TOO_MANY_GPUS: "lower --gpus; see hosts and GPUs with: gpuq status",
    ErrorCode.HOST_NOT_ENABLED: "drop --host or enable the host for this project in the config",
    ErrorCode.INVALID_STATE: "check the job's state first: gpuq show <ID>",
    ErrorCode.IDEMPOTENCY_CONFLICT: "use a different --idempotency-key for a different job",
    ErrorCode.NO_PROFILE: "pass --vram <peak>, e.g. --vram 40G (profiles: gpuq profiles)",
    ErrorCode.JOB_NOT_FOUND: "list jobs with: gpuq jobs  (finished jobs: gpuq history)",
    ErrorCode.UNKNOWN_DEPENDENCY: "check the IDs given to --after-ok with: gpuq jobs",
    ErrorCode.UNKNOWN_HOST: "see configured hosts with: gpuq status",
    ErrorCode.PROFILE_NOT_FOUND: "list profiles with: gpuq profiles",
    ErrorCode.DAEMON_UNAVAILABLE: "start it with: gpuq daemon start",
    ErrorCode.DAEMON_RECOVERING: "retry in a few seconds; reads work, placement is paused",
    ErrorCode.HOST_UNREACHABLE: "check the host with: gpuq doctor",
    ErrorCode.GPU_UNAVAILABLE: "check GPUs with: gpuq status and gpuq doctor",
    ErrorCode.LAUNCH_FAILED: "inspect the job with: gpuq show <ID>; then gpuq doctor",
    ErrorCode.CONFIG_ERROR: "fix the config file (path: $GPUQ_CONFIG or ~/.config/gpuq/config.yaml)",
    ErrorCode.PROTOCOL_ERROR: "restart the daemon after upgrading: gpuq daemon stop",
    ErrorCode.INTERNAL: "run: gpuq doctor (and see the daemon log)",
    ErrorCode.JOB_FAILED: "inspect the job with: gpuq show <ID>",
    ErrorCode.TIMEOUT: "wait again with: gpuq wait <ID>",
}


class ExitWith(Exception):  # noqa: N818 - control flow, not an error
    """Raised by commands to finish with a specific process exit code."""

    def __init__(self, code: int | ExitCode) -> None:
        super().__init__(int(code))
        self.code = int(code)


# --------------------------------------------------------------------------- mode


def json_requested(flag: bool = False) -> bool:
    return flag or os.environ.get("GPUQ_OUTPUT", "").strip().lower() == "json"


# --------------------------------------------------------------------------- writers


def out(text: str = "") -> None:
    sys.stdout.write(text + "\n")


def err(text: str = "") -> None:
    sys.stderr.write(text + "\n")


def flush() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.flush()
        except (OSError, ValueError):
            pass


def is_tty(stream: Any = None) -> bool:
    s = stream if stream is not None else sys.stdout
    try:
        return bool(s.isatty())
    except (AttributeError, ValueError):
        return False


# --------------------------------------------------------------------------- JSON


def humanize(obj: Any) -> Any:
    """Add ``*_h`` siblings for ``*_mib*`` (memory) and ``*_s`` (seconds) numeric keys."""
    if isinstance(obj, list):
        return [humanize(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    res: dict[str, Any] = {}
    for k, v in obj.items():
        res[k] = humanize(v) if k != "env" else v
    for k, v in obj.items():
        if isinstance(v, bool) or not isinstance(v, int | float):
            continue
        if "_mib" in k:
            hk = k[: k.index("_mib")] + "_h"
            res.setdefault(hk, format_mib(v))
        elif k.endswith("_s"):
            hk = k[:-2] + "_h"
            res.setdefault(hk, format_duration(v))
    return res


def with_schema(data: dict[str, Any]) -> dict[str, Any]:
    d = humanize(data)
    d["schema_version"] = SCHEMA_VERSION
    return d


def dumps(data: dict[str, Any], *, indent: int | None = None) -> str:
    return json.dumps(with_schema(data), ensure_ascii=False, indent=indent)


def emit_json(data: dict[str, Any]) -> None:
    out(dumps(data))


def emit_ndjson(data: dict[str, Any]) -> None:
    out(dumps(data))
    flush()


# --------------------------------------------------------------------------- errors


def with_default_hint(e: GpuqError) -> GpuqError:
    if not e.hint:
        e.hint = DEFAULT_HINTS.get(e.code, "run: gpuq help")
    return e


def render_error(e: GpuqError, *, as_json: bool) -> int:
    """Print an error (stderr text, or a JSON object on stdout) and return its exit code."""
    with_default_hint(e)
    if as_json:
        emit_json({"error": e.to_dict()})
    else:
        err(f"error[{e.code.value}]: {e.message}")
        err(f"hint: {e.hint}")
    return int(e.exit_code)


# --------------------------------------------------------------------------- formatting


def parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


def rel_time(ts: str | None, now: datetime | None = None) -> str:
    """ISO timestamp -> ``2h13m ago`` / ``in 5m`` / ``-``."""
    dt = parse_iso(ts)
    if dt is None:
        return "-"
    delta = ((now or datetime.now(UTC)) - dt).total_seconds()
    if delta >= 0:
        return f"{format_duration(delta)} ago"
    return f"in {format_duration(-delta)}"


def with_abs(ts: str | None) -> str:
    """``2h13m ago (2026-12-07T09:00:00Z)``"""
    if not ts:
        return "-"
    return f"{rel_time(ts)} ({ts})"


def gib(mib: int | float | None) -> str:
    return format_mib(mib)


def truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return text[: max(0, width - 3)] + "..."
