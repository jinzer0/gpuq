"""IPC client behaviour: request/stream, errors, autostart-once, no autostart for help/doctor."""

from __future__ import annotations

import pytest

from gpuq.config import load_config
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.ipc_client import IpcClient


def test_request_returns_data(cli_env, daemon):
    daemon.on("show", {"job_id": 3, "state": "RUNNING"})
    c = IpcClient(load_config())
    assert c.request("show", {"job_id": 3}) == {"job_id": 3, "state": "RUNNING"}
    assert daemon.requests == [("show", {"job_id": 3})]


def test_error_reply_raises_gpuqerror(cli_env, daemon):
    def boom(_a):
        raise GpuqError(ErrorCode.JOB_NOT_FOUND, "nope", hint="h")

    daemon.on("show", boom)
    with pytest.raises(GpuqError) as ei:
        IpcClient(load_config()).request("show", {"job_id": 1})
    assert ei.value.code == ErrorCode.JOB_NOT_FOUND and ei.value.hint == "h"


def test_stream_yields_events_then_data(cli_env, daemon):
    def h(_a):
        yield {"lines": ["a"]}
        yield {"lines": ["b"]}
        return {"done": 1}

    daemon.on("logs", h)
    s = IpcClient(load_config()).stream("logs", {"follow": True})
    assert list(s) == [{"lines": ["a"]}, {"lines": ["b"]}]
    assert s.data == {"done": 1}


def test_stream_error_after_events(cli_env, daemon):
    def h(_a):
        yield {"lines": ["a"]}
        raise GpuqError(ErrorCode.INTERNAL, "mid-stream")

    daemon.on("logs", h)
    s = IpcClient(load_config()).stream("logs", {})
    got = []
    with pytest.raises(GpuqError, match="mid-stream"):
        for ev in s:
            got.append(ev)
    assert got == [{"lines": ["a"]}]


def test_autostart_called_once_then_unavailable(cli_env):
    c = IpcClient(load_config())
    with pytest.raises(GpuqError) as ei:
        c.request("status", {})
    assert ei.value.code == ErrorCode.DAEMON_UNAVAILABLE
    assert "gpuq daemon start" in ei.value.hint and "daemon.log" in ei.value.hint
    assert cli_env.autostart_calls == ["ensure_running"]


def test_autostart_disabled(cli_env):
    with pytest.raises(GpuqError) as ei:
        IpcClient(load_config(), autostart=False).request("status", {})
    assert ei.value.code == ErrorCode.DAEMON_UNAVAILABLE
    assert cli_env.autostart_calls == []


def test_is_up(cli_env, daemon):
    assert IpcClient(load_config()).is_up() is True
    daemon.stop()
    assert IpcClient(load_config()).is_up() is False


def test_connection_closed_midway(cli_env, daemon):
    import socket as _s

    # a server that closes without a final message
    daemon.stop()
    srv = _s.socket(_s.AF_UNIX, _s.SOCK_STREAM)
    srv.bind(cli_env.sock)
    srv.listen(1)
    import threading

    def serve():
        conn, _ = srv.accept()
        conn.recv(1000)
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    try:
        with pytest.raises(GpuqError) as ei:
            IpcClient(load_config(), autostart=False).request("status", {})
        assert ei.value.code == ErrorCode.DAEMON_UNAVAILABLE
    finally:
        srv.close()
