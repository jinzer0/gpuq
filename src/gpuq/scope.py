"""Run a long-lived process in its own transient systemd user scope.

A process started from an agent session (terminal app, IDE, Claude Code, ...) stays in that
session's cgroup even after ``setsid``. When the session ends, systemd stops its cgroup and
the process dies without a trace. ``systemd-run --user --scope`` moves the process into a
new scope owned by the user's systemd manager, so it outlives whatever started it. Nothing is
installed: the scope disappears when its last process exits (``--collect``).

The scope is a *scope*, not a service: systemd-run execs the command in place, so open file
descriptors (the daemon's flock) and the environment are inherited, and children (job shims)
stay in the scope and are not killed when the daemon exits.

If systemd is not usable (no user manager, container, macOS) callers fall back to a plain
detached spawn; ``gpuq doctor`` warns about it. ``GPUQ_SYSTEMD_SCOPE=0`` disables the scope.
"""

from __future__ import annotations

import os
import pwd
import secrets
import shutil
import sys
from collections.abc import Mapping

SCOPE_ENV = "GPUQ_SYSTEMD_SCOPE"


def _runtime_dir() -> str:
    return f"/run/user/{os.getuid()}"


def disabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return env.get(SCOPE_ENV, "").strip().lower() in ("0", "false", "no", "off")


def support(env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """(usable, reason). ``reason`` explains why not when unusable."""
    if disabled(env):
        return False, f"disabled by {SCOPE_ENV}=0"
    if not sys.platform.startswith("linux"):
        return False, "not Linux"
    if not os.path.isdir("/run/systemd/system"):
        return False, "systemd is not the init system"
    if shutil.which("systemd-run") is None:
        return False, "systemd-run not found"
    if not os.path.exists(os.path.join(_runtime_dir(), "bus")):
        return False, f"no systemd user bus at {_runtime_dir()}/bus"
    return True, "ok"


def linger_enabled() -> bool | None:
    """True/False if known; None if the user name cannot be resolved."""
    try:
        name = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return None
    return os.path.exists(f"/var/lib/systemd/linger/{name}")


def wrap(argv: list[str], unit_prefix: str) -> list[str]:
    """``argv`` run inside a new transient user scope ``<unit_prefix>-<random>.scope``."""
    unit = f"{unit_prefix}-{secrets.token_hex(4)}"
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        f"--unit={unit}",
        "--property=TasksMax=infinity",  # training jobs spawn many threads/dataloader workers
        "--",
        *argv,
    ]


def scope_env(env: dict[str, str]) -> dict[str, str]:
    """``env`` with what systemd-run --user needs to find the user manager."""
    env = dict(env)
    env.setdefault("XDG_RUNTIME_DIR", _runtime_dir())
    return env


def current_unit(pid: int | str = "self") -> str | None:
    """Last path component of the process's cgroup (e.g. ``gpuq-daemon-1a2b3c4d.scope``)."""
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            for line in f:
                if line.startswith("0::"):
                    return line.strip().rsplit("/", 1)[-1] or None
    except OSError:
        pass
    return None
