"""Run the daemon as a transient systemd user service so it outlives whatever started it.

Why a *service* (started by systemd) and not just ``setsid`` or a ``--scope``: a process
started from a terminal app or agent session is that session's descendant. Session managers
kill their descendants when the session ends: by cgroup (systemd session scopes) or by walking
the process tree from a child subreaper (agent launchers do this; ``setsid`` and double fork do
not escape it, orphans are re-parented to the subreaper). A transient service is forked by the
user's systemd manager, so it is neither in the session's cgroup nor in its process tree.

Nothing is installed: ``systemd-run --user --collect`` creates the unit on the fly and it is
garbage-collected when the daemon exits. ``KillMode=process`` means stopping the unit only
stops the daemon; job shims it started keep running. ``OOMPolicy=continue`` keeps the daemon
up when the kernel OOM-kills a job in its cgroup.

If systemd is not usable (no user manager, container, macOS) the caller falls back to a plain
detached spawn; ``gpuq doctor`` warns about it. ``GPUQ_SYSTEMD=0`` disables the unit.
"""

from __future__ import annotations

import os
import pwd
import re
import secrets
import shutil
import sys
from collections.abc import Mapping

SYSTEMD_ENV = "GPUQ_SYSTEMD"
LOCK_WAIT_ENV = "GPUQ_LOCK_WAIT_S"  # the service takes the flock itself; wait for the starter

# Environment the daemon needs (a service does not inherit the caller's environment).
# Job environments come from each submit, not from the daemon, so nothing else is passed.
_ENV_NAMES = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "TZ",
        "SSH_AUTH_SOCK",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "LD_LIBRARY_PATH",
    }
)
_ENV_PREFIXES = ("GPUQ_", "CUDA_", "NVIDIA_", "LC_", "XDG_")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _runtime_dir() -> str:
    return f"/run/user/{os.getuid()}"


def disabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return env.get(SYSTEMD_ENV, "").strip().lower() in ("0", "false", "no", "off")


def support(env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """(usable, reason). ``reason`` explains why not when unusable."""
    if disabled(env):
        return False, f"disabled by {SYSTEMD_ENV}=0"
    if not sys.platform.startswith("linux"):
        return False, "not Linux"
    if not os.path.isdir("/run/systemd/system"):
        return False, "systemd is not the init system"
    if shutil.which("systemd-run") is None:
        return False, "systemd-run not found"
    if not os.path.exists(os.path.join(_runtime_dir(), "systemd", "private")):
        return False, f"no systemd user manager at {_runtime_dir()}"
    return True, "ok"


def linger_enabled() -> bool | None:
    """True/False if known; None if the user name cannot be resolved."""
    try:
        name = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return None
    return os.path.exists(f"/var/lib/systemd/linger/{name}")


def service_env(env: Mapping[str, str]) -> dict[str, str]:
    """The part of ``env`` passed to the service (no newlines: systemd-run --setenv)."""
    return {
        k: v
        for k, v in env.items()
        if (k in _ENV_NAMES or k.startswith(_ENV_PREFIXES))
        and _ENV_NAME_RE.match(k)
        and "\n" not in v
    }


def wrap(
    argv: list[str],
    unit_prefix: str,
    env: Mapping[str, str],
    log_path: str,
    cwd: str,
) -> list[str]:
    """``argv`` as a new transient user service ``<unit_prefix>-<random>.service``."""
    unit = f"{unit_prefix}-{secrets.token_hex(4)}"
    out = [
        "systemd-run",
        "--user",
        "--quiet",
        "--collect",
        "--service-type=exec",
        f"--unit={unit}",
        f"--working-directory={cwd}",
        "--property=KillMode=process",  # stopping the daemon never stops its jobs
        "--property=OOMPolicy=continue",  # a job OOM-killed in this cgroup is not fatal
        "--property=TasksMax=infinity",  # training jobs spawn many threads/workers
        "--property=StandardInput=null",
        f"--property=StandardOutput=append:{log_path}",
        f"--property=StandardError=append:{log_path}",
    ]
    for k, v in sorted(service_env(env).items()):
        out.append(f"--setenv={k}={v}")
    return [*out, "--", *argv]


def client_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` with what systemd-run --user needs to find the user manager."""
    out = dict(env)
    out.setdefault("XDG_RUNTIME_DIR", _runtime_dir())
    return out


def current_unit(pid: int | str = "self") -> str | None:
    """Last path component of the process's cgroup (e.g. ``gpuq-daemon-1a2b3c4d.service``)."""
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            for line in f:
                if line.startswith("0::"):
                    return line.strip().rsplit("/", 1)[-1] or None
    except OSError:
        pass
    return None
