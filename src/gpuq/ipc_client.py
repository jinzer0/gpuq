"""Client side of the CLI <-> daemon protocol (see ``gpuq.contracts.ipc``).

* ``IpcClient.request(cmd, args)`` -> final ``data`` dict (raises ``GpuqError`` for error replies).
* ``IpcClient.stream(cmd, args)`` -> ``EventStream``: iterate it for event payloads; the final
  ``data`` is available as ``.data`` once the iteration finished.
* A failed connection triggers ``gpuq.daemon.ensure_running`` exactly once (when ``autostart``),
  then one retry. Any failure ends in ``DAEMON_UNAVAILABLE`` with a ``gpuq daemon start`` hint.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

from gpuq.config import Config
from gpuq.contracts import ipc
from gpuq.contracts.errors import ErrorCode, GpuqError

CONNECT_TIMEOUT_S = 5.0
READ_TIMEOUT_S = 60.0
PROBE_TIMEOUT_S = 0.5
AUTOSTART_TIMEOUT_S = 10.0


def socket_path(config: Config) -> str:
    return str(config.path(config.storage.socket))


def _unavailable(config: Config, why: str) -> GpuqError:
    log = config.path(config.storage.daemon_log)
    return GpuqError(
        ErrorCode.DAEMON_UNAVAILABLE,
        f"cannot reach the gpuq daemon ({why})",
        hint=f"start it with: gpuq daemon start (log: {log})",
    )


class EventStream:
    """Iterator over stream events of one request; ``.data`` holds the final data."""

    def __init__(self, sock: socket.socket, config: Config) -> None:
        self._sock = sock
        self._config = config
        self.data: dict[str, Any] | None = None
        self._messages = ipc.iter_messages(sock)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        try:
            for msg in self._messages:
                if "event" in msg and not msg.get("done"):
                    yield msg["event"]
                    continue
                if msg.get("done") or not msg.get("ok", True):
                    self.data = ipc.raise_if_error(msg)
                    return
            raise _unavailable(self._config, "connection closed before the reply finished")
        except (TimeoutError, OSError) as e:
            raise _unavailable(self._config, f"connection lost: {e}") from e
        finally:
            self.close()

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class IpcClient:
    def __init__(
        self,
        config: Config,
        *,
        autostart: bool = True,
        connect_timeout_s: float = CONNECT_TIMEOUT_S,
        read_timeout_s: float | None = READ_TIMEOUT_S,
    ) -> None:
        self.config = config
        self.autostart = autostart
        self.connect_timeout_s = connect_timeout_s
        self.read_timeout_s = read_timeout_s

    # ------------------------------------------------------------------ connect
    def _connect_once(self) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.connect_timeout_s)
        try:
            sock.connect(socket_path(self.config))
        except OSError:
            sock.close()
            raise
        return sock

    def connect(self) -> socket.socket:
        try:
            return self._connect_once()
        except OSError as first:
            err = first
        if self.autostart and self._try_autostart():
            try:
                return self._connect_once()
            except OSError as second:
                err = second
        raise _unavailable(self.config, f"socket {socket_path(self.config)}: {err}")

    def _try_autostart(self) -> bool:
        try:
            import gpuq.daemon as daemon  # lazy: owned by another task, may be a stub

            return bool(daemon.ensure_running(self.config, AUTOSTART_TIMEOUT_S))
        except Exception:  # noqa: BLE001 - incl. NotImplementedError: treat as failure
            return False

    def is_up(self) -> bool:
        """Cheap liveness probe (never auto-starts)."""
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(PROBE_TIMEOUT_S)
            try:
                sock.connect(socket_path(self.config))
            finally:
                sock.close()
            return True
        except OSError:
            return False

    # ------------------------------------------------------------------ calls
    def _open(self, cmd: str, args: dict[str, Any], read_timeout_s: float | None) -> socket.socket:
        sock = self.connect()
        try:
            sock.settimeout(read_timeout_s)
            ipc.send(sock, ipc.make_request(cmd, args))
        except OSError as e:
            sock.close()
            raise _unavailable(self.config, f"send failed: {e}") from e
        return sock

    def request(
        self, cmd: str, args: dict[str, Any] | None = None, *, timeout_s: float | None = -1
    ) -> dict[str, Any]:
        """Send one request and return the final ``data`` (events are ignored)."""
        rt = self.read_timeout_s if timeout_s == -1 else timeout_s
        stream = EventStream(self._open(cmd, args or {}, rt), self.config)
        for _ in stream:
            pass
        return stream.data or {}

    def stream(
        self, cmd: str, args: dict[str, Any] | None = None, *, timeout_s: float | None = None
    ) -> EventStream:
        """Open a streaming request; ``timeout_s`` is the max silence between messages."""
        return EventStream(self._open(cmd, args or {}, timeout_s), self.config)
