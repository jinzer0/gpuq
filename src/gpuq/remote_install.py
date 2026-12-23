"""Install (or upgrade) the stdlib-only gpuq agent on an SSH host (PLAN §12.3).

Copies ``gpuq_agent.py``, ``jobdir.py`` and ``shim.py`` from the installed package into
``~/<remote_dir>`` on the host and verifies with ``python3 gpuq_agent.py version``. Nothing
else is installed remotely; the host only needs ``python3`` and non-interactive ssh.
"""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Callable
from pathlib import Path

import gpuq

DEFAULT_REMOTE_DIR = ".local/share/gpuq/agent"  # relative to the remote $HOME
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]

Runner = Callable[..., subprocess.CompletedProcess]


def agent_files() -> list[Path]:
    pkg = Path(gpuq.__file__).resolve().parent
    return [
        pkg / "agent" / "gpuq_agent.py",
        pkg / "contracts" / "jobdir.py",
        pkg / "executor" / "shim.py",
    ]


def remote_dir_from_agent_path(agent_path: str | None) -> str:
    """``~/.local/share/gpuq/agent/gpuq_agent.py`` -> ``.local/share/gpuq/agent``."""
    if not agent_path:
        return DEFAULT_REMOTE_DIR
    d = agent_path.rsplit("/", 1)[0] if "/" in agent_path else "."
    for prefix in ("~/", "$HOME/"):
        if d.startswith(prefix):
            return d[len(prefix) :]
    return d


def install(
    target: str,
    remote_dir: str = DEFAULT_REMOTE_DIR,
    run: Runner = subprocess.run,
    log: Callable[[str], None] = print,
) -> str:
    """Install on ``target`` (an ssh destination). Returns the agent's version line.
    Raises RuntimeError with the failing step on error."""
    files = agent_files()
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise RuntimeError(f"agent files missing from the gpuq package: {missing}")
    q = shlex.quote(remote_dir)
    dest = remote_dir if remote_dir.startswith("/") else f'"$HOME"/{q}'

    def step(what: str, argv: list[str]) -> str:
        log(f"==> {what}")
        cp = run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        if cp.returncode != 0:
            detail = (cp.stderr or cp.stdout or "").strip()[-500:]
            raise RuntimeError(f"{what} failed (exit {cp.returncode}): {detail}")
        return cp.stdout

    step(
        f"creating ~/{remote_dir} on {target}",
        [
            "ssh",
            *SSH_OPTS,
            target,
            f'mkdir -p -m 700 {dest} "$HOME/.local/share/gpuq/jobs" '
            f'&& chmod 700 "$HOME/.local/share/gpuq"',
        ],
    )
    step(
        "copying agent files", ["scp", "-q", *SSH_OPTS, *map(str, files), f"{target}:{remote_dir}/"]
    )
    step(
        "setting permissions",
        [
            "ssh",
            *SSH_OPTS,
            target,
            f"cd {dest} && chmod 755 gpuq_agent.py shim.py && chmod 644 jobdir.py",
        ],
    )
    out = step("verifying", ["ssh", *SSH_OPTS, target, f"python3 {dest}/gpuq_agent.py version"])
    return out.strip()
