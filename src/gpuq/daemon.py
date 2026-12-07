"""Scheduler daemon (owned by task D). Stub signatures for other tasks; D replaces this."""

from __future__ import annotations

from gpuq.config import Config


def ensure_running(config: Config, timeout_s: float = 10.0) -> bool:
    """Start the daemon in the background if it is not running (flock-serialized) and wait
    until its socket accepts connections. Returns True if a daemon is reachable.
    Used by the CLI for auto-start (PLAN §12.1)."""
    raise NotImplementedError


def stop(config: Config, timeout_s: float = 30.0) -> bool:
    """Ask a running daemon to exit (jobs keep running). True if it stopped."""
    raise NotImplementedError


def main() -> None:
    """Foreground entry point: ``python -m gpuq.daemon`` (used by ensure_running)."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
