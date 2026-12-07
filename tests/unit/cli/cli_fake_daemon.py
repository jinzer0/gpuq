"""Scriptable fake IPC server (Unix socket, one thread per connection) for the CLI tests.

Handlers: ``fake.on(cmd, handler)`` where ``handler(args)`` returns the final ``data`` dict,
raises ``GpuqError`` (-> error reply), or is a generator yielding stream events and
returning the final data. Every request is recorded in ``fake.requests`` as ``(cmd, args)``.
"""

from __future__ import annotations

import inspect
import os
import socket
import threading
from collections.abc import Callable
from typing import Any

from gpuq.contracts import ipc
from gpuq.contracts.errors import ErrorCode, GpuqError


class FakeDaemon:
    def __init__(self, path: str) -> None:
        self.path = path
        self.handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def on(self, cmd: str, handler: Callable[[dict[str, Any]], Any] | dict[str, Any]) -> None:
        self.handlers[cmd] = handler if callable(handler) else (lambda _a, _d=handler: _d)

    def calls(self, cmd: str) -> list[dict[str, Any]]:
        return [a for c, a in self.requests if c == cmd]

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> FakeDaemon:
        if os.path.exists(self.path):
            os.unlink(self.path)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(self.path)
        self._sock.listen(16)
        self._sock.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self._sock:
            self._sock.close()
        if os.path.exists(self.path):
            os.unlink(self.path)

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    # ------------------------------------------------------------------ one connection
    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(5)
            msg = next(ipc.iter_messages(conn))
            cmd, args = msg["cmd"], msg.get("args", {})
            self.requests.append((cmd, args))
            handler = self.handlers.get(cmd)
            if handler is None:
                ipc.send(
                    conn,
                    ipc.make_error(GpuqError(ErrorCode.INTERNAL, f"no fake handler for {cmd}")),
                )
                return
            try:
                result = handler(args)
                if inspect.isgenerator(result):
                    while True:
                        try:
                            ev = next(result)
                        except StopIteration as stop:
                            result = stop.value
                            break
                        ipc.send(conn, ipc.make_event(ev))
                ipc.send(conn, ipc.make_ok(result))
            except GpuqError as e:
                ipc.send(conn, ipc.make_error(e))
        except (OSError, StopIteration):
            pass
        finally:
            conn.close()


# --------------------------------------------------------------------------- canned data


def gpu(
    name: str = "local:1",
    total: int = 183_000,
    free: int = 24_000,
    eff: int = 21_000,
    **kw: Any,
) -> dict[str, Any]:
    return {
        "gpu": name,
        "host": name.split(":")[0],
        "index": int(name.split(":")[1]),
        "uuid": None,
        "model": "B200",
        "ok": True,
        "error": None,
        "total_mib": total,
        "used_mib": total - free,
        "free_mib": free,
        "managed_used_mib": 100_000,
        "external_used_mib": total - free - 100_000,
        "reserved_mib": 120_000,
        "pending_reservation_mib": 0,
        "effective_free_mib": eff,
        "job_ids": [1001],
        "drained_for": None,
        "stagger_until_job": None,
        **kw,
    }


def status_data(project: str | None = None) -> dict[str, Any]:
    counts = {"protein": {"running": 2, "pending": 1, "blocked": 0}}
    if project and project not in counts:
        counts[project] = {"running": 0, "pending": 0, "blocked": 0}
    return {
        "daemon": {
            "pid": 4242,
            "version": "0.1.0",
            "schema_version": 1,
            "started_at": "2026-12-07T09:00:00Z",
            "uptime_s": 8000.0,
            "recovering": False,
        },
        "gpus": [gpu("local:1"), gpu("local:2", free=6_000, eff=3_000, drained_for=1002)],
        "drains": [
            {
                "job_id": 1002,
                "gpus": ["local:2"],
                "reason": "starvation",
                "since_at": "2026-12-07T10:00:00Z",
            }
        ],
        "project_counts": counts,
        "totals": {"total_mib": 366_000},
    }


def job(job_id: int = 1001, state: str = "RUNNING", **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "job_id": job_id,
        "project": "protein",
        "name": "exp1",
        "state": state,
        "flags": [],
        "gpus": 1,
        "assigned_gpus": ["local:1"] if state not in ("PENDING", "BLOCKED") else [],
        "vram_mib": 40_960,
        "reserved_mib_per_gpu": 45_056,
        "current_mib": 30_000,
        "peak_mib": 39_000,
        "submitted_at": "2026-12-07T09:00:00Z",
        "started_at": "2026-12-07T09:01:00Z",
        "finished_at": None,
        "waiting_s": 60.0,
        "runtime_s": 3720.0,
        "exit_code": None,
        "retry_count": 0,
        "command": "python train.py --epochs 3",
    }
    base.update(kw)
    return base
