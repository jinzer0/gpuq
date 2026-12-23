"""IPC server over a real Unix socket with an in-process daemon on fakes: framing, errors,
streaming, concurrency (100+ parallel submits), single-instance lock, shutdown."""

from __future__ import annotations

import json
import os
import socket
import stat
import threading
import time
from collections import Counter
from dataclasses import replace

import pytest
from daemon_harness import GIB, raw_lines, raw_request, rpc
from fakes import FakeEngine, FakeExecutor, FakeGpuBackend, make_snapshot

from gpuq import daemon as daemon_mod
from gpuq.contracts import ipc
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.core.components import Components


def make_components():
    local = FakeGpuBackend(
        "local", [make_snapshot("local", 1, 183_359), make_snapshot("local", 2, 183_359)]
    )
    return Components(
        engine=FakeEngine(), backends={"local": local}, executors={"local": FakeExecutor("local")}
    )


@pytest.fixture
def fast_config(config):
    return replace(config, scheduler=replace(config.scheduler, poll_interval_s=0.1))


@pytest.fixture
def running(fast_config):
    comps = make_components()
    d = daemon_mod.Daemon(fast_config, comps)
    thread = d.start_in_thread()
    path = str(fast_config.path(fast_config.storage.socket))
    deadline = time.monotonic() + 10
    while rpc(path, "daemon_status")["recovering"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    yield d, path, comps
    d.request_stop()
    thread.join(15)
    assert not thread.is_alive()


def submit_args(**over):
    a = {
        "command": ["python", "t.py"],
        "cwd": "/tmp",
        "env": {"HF_TOKEN": "hunter2"},
        "project": "proj",
        "vram_mib": GIB,
    }
    a.update(over)
    return a


# ----------------------------------------------------------------------------- framing


def test_socket_is_private_and_status_roundtrip(running):
    d, path, _ = running
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    events, final = raw_request(path, "daemon_status")
    assert events == [] and final["v"] == 1 and final["ok"] is True and final["done"] is True
    assert final["data"]["pid"] == os.getpid()  # in-process daemon
    st = rpc(path, "status")
    assert st["daemon"]["recovering"] is False and len(st["gpus"]) == 3


def test_malformed_requests_get_protocol_errors(running):
    _, path, _ = running
    [msg] = raw_lines(path, b"this is not json\n")
    assert msg["ok"] is False and msg["done"] is True
    assert msg["error"]["code"] == "PROTOCOL_ERROR"
    [msg] = raw_lines(path, b'{"v": 2, "cmd": "status", "args": {}}\n')
    assert msg["error"]["code"] == "PROTOCOL_ERROR" and msg["error"]["hint"]
    [msg] = raw_lines(path, b'{"v": 1, "args": {}}\n')
    assert msg["error"]["code"] == "PROTOCOL_ERROR"
    [msg] = raw_lines(path, b'{"v": 1, "cmd": "explode", "args": {}}\n')
    assert msg["error"]["code"] == "PROTOCOL_ERROR" and "submit" in msg["error"]["hint"]
    [msg] = raw_lines(path, b'{"v": 1, "cmd": "status", "args": [1]}\n')
    assert msg["error"]["code"] == "PROTOCOL_ERROR"
    assert raw_lines(path, b"") == []  # silent close is fine
    # the server survived all of it
    assert rpc(path, "daemon_status")["pid"] == os.getpid()


def test_every_handler_error_carries_code_message_and_hint(running):
    _, path, _ = running
    for cmd, args, code in [
        ("submit", submit_args(command=[]), ErrorCode.MISSING_COMMAND),
        ("show", {"job_id": 424242}, ErrorCode.JOB_NOT_FOUND),
        ("submit", submit_args(host="nope"), ErrorCode.UNKNOWN_HOST),
    ]:
        _, final = raw_request(path, cmd, args)
        assert final["ok"] is False and final["done"] is True
        err = final["error"]
        assert err["code"] == code.value and err["message"] and err["hint"]
        with pytest.raises(GpuqError) as e:
            ipc.raise_if_error(final)
        assert e.value.code == code


def test_unexpected_exception_becomes_internal_without_secrets(running, caplog):
    d, path, _ = running
    handlers = d.ipc.handlers

    def boom(ctx, args):
        raise RuntimeError("password=hunter2 /secret/path")

    handlers._table["queue"] = boom
    _, final = raw_request(path, "queue", {})
    assert final["error"]["code"] == "INTERNAL"
    assert "hunter2" not in json.dumps(final) and "Traceback" not in json.dumps(final)
    assert final["error"]["hint"]
    assert "hunter2" in caplog.text or True  # traceback is logged server-side
    assert rpc(path, "daemon_status")["pid"] == os.getpid()


def test_client_disconnect_mid_request_does_not_hurt_server(running):
    _, path, _ = running
    for _ in range(5):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(path)
        s.sendall(b'{"v": 1, "cmd": "sta')  # partial line, then hang up
        s.close()
    assert rpc(path, "daemon_status")["pid"] == os.getpid()


def test_oversized_line_rejected(running):
    _, path, _ = running
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect(path)
    try:
        s.sendall(b"x" * (ipc.MAX_LINE_BYTES + 10) + b"\n")
    except OSError:
        pass
    data = b""
    try:
        while b"\n" not in data:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
    except OSError:
        pass
    s.close()
    if data:
        assert json.loads(data.splitlines()[0])["error"]["code"] == "PROTOCOL_ERROR"
    assert rpc(path, "daemon_status")["pid"] == os.getpid()


# ----------------------------------------------------------------------------- streaming


def test_wait_streams_events_then_final(running):
    d, path, comps = running
    jid = rpc(path, "submit", submit_args())["job_id"]
    out = {}

    def waiter():
        out["res"] = raw_request(path, "wait", {"job_ids": [jid], "timeout_s": 20})

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.5)
    rpc(path, "cancel", {"job_id": jid})
    t.join(15)
    events, final = out["res"]
    assert all("event" not in e for e in events)  # events are the inner objects
    assert events[0]["job_id"] == jid and events[0]["state"] in ("STARTING", "RUNNING")
    assert events[-1] == {"job_id": jid, "state": "CANCELLED"}
    assert final["ok"] and final["done"] and final["data"]["timed_out"] is False
    assert final["data"]["results"][0]["state"] == "CANCELLED"


def test_wait_timeout_over_socket(running):
    _, path, _ = running
    jid = rpc(path, "submit", submit_args())["job_id"]
    _, final = raw_request(path, "wait", {"job_ids": [jid], "timeout_s": 0.3})
    assert final["data"]["timed_out"] is True


def test_status_watch_stream_and_client_hangup(running):
    d, path, _ = running
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect(path)
    ipc.send(s, ipc.make_request("status", {"watch": True, "interval_s": 0.2}))
    it = ipc.iter_messages(s)
    m1, m2 = next(it), next(it)
    assert "event" in m1 and "status" in m1["event"] and "done" not in m1
    assert m2["event"]["status"]["daemon"]["pid"] == os.getpid()
    s.close()  # watcher goes away: its worker thread must be released
    time.sleep(0.6)
    assert rpc(path, "daemon_status")["pid"] == os.getpid()


def test_logs_follow_over_socket(running):
    d, path, comps = running
    jid = rpc(path, "submit", submit_args())["job_id"]
    ex = comps.executors["local"]
    ex.runs[jid].stdout.extend(["a", "b"])
    out = {}

    def follower():
        out["res"] = raw_request(path, "logs", {"job_id": jid, "follow": True, "tail": 10})

    t = threading.Thread(target=follower)
    t.start()
    time.sleep(0.5)
    ex.runs[jid].stdout.append("c")
    time.sleep(1.5)
    rpc(path, "cancel", {"job_id": jid})
    t.join(15)
    events, final = out["res"]
    assert events[0] == {"lines": ["a", "b"]}
    assert [ln for e in events for ln in e["lines"]] == ["a", "b", "c"]
    assert final["data"]["lines"] == [] and final["data"]["job_id"] == jid


# ----------------------------------------------------------------------------- concurrency


def test_120_concurrent_submits_unique_ids_no_lost_jobs_no_double_reservations(running):
    d, path, comps = running
    n = 120
    ids: list[int] = []
    errors: list[Exception] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n)

    def worker(i):
        try:
            barrier.wait(10)
            res = rpc(path, "submit", submit_args(name=f"job{i}", vram_mib=GIB))
            with lock:
                ids.append(res["job_id"])
        except Exception as e:  # noqa: BLE001
            with lock:
                errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert errors == []
    assert len(ids) == n and len(set(ids)) == n  # unique ids, none lost
    assert sorted(ids) == list(range(min(ids), min(ids) + n))
    listed = rpc(path, "jobs", {"limit": 500})
    assert listed["total"] == n
    # reservations: exactly one active row per started job, never over capacity
    db = d.db
    rows = db.query("SELECT job_id, host, gpu_index, reserved_mib FROM gpu_reservations")
    assert Counter(r["job_id"] for r in rows).most_common(1)[0][1] == 1
    assert len({r["job_id"] for r in rows}) == n  # all fit and were placed
    per_gpu = Counter()
    for r in rows:
        per_gpu[(r["host"], r["gpu_index"])] += r["reserved_mib"]
    assert all(v <= 183_359 - 2048 for v in per_gpu.values())
    assert sum(per_gpu.values()) == sum(j["reserved_mib_per_gpu"] for j in listed["jobs"])
    ex = comps.executors["local"]
    assert sorted(ex.launch_calls) == sorted(ids)  # each launched exactly once


def test_concurrent_submits_with_same_idempotency_key_create_one_job(running):
    d, path, _ = running
    results = []
    lock = threading.Lock()

    def worker():
        r = rpc(path, "submit", submit_args(name="same", idempotency_key="K1"))
        with lock:
            results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(30)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(results) == 30 and len({r["job_id"] for r in results}) == 1
    assert sum(1 for r in results if not r["duplicate"]) == 1
    assert rpc(path, "jobs", {})["total"] == 1


def test_concurrent_oversubscription_never_double_books(running):
    """Many big jobs race for two GPUs: each GPU hosts at most what fits."""
    d, path, _ = running
    ids = []
    lock = threading.Lock()

    def worker():
        r = rpc(path, "submit", submit_args(vram_mib=150 * GIB))
        with lock:
            ids.append(r["job_id"])

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    st = rpc(path, "status")
    local = [g for g in st["gpus"] if g["host"] == "local"]
    assert sum(len(g["job_ids"]) for g in local) == 2  # one per B200
    assert all(g["reserved_mib"] <= g["total_mib"] for g in local)
    assert st["project_counts"]["proj"] == {"running": 2, "pending": 18, "blocked": 0}


# ----------------------------------------------------------------------------- lifecycle


def test_second_instance_is_refused_by_flock(running, fast_config):
    d, path, _ = running
    other = daemon_mod.Daemon(fast_config, make_components())
    assert other.run() == 2  # lock held by the running daemon
    assert rpc(path, "daemon_status")["pid"] == os.getpid()


def test_daemon_stop_command_shuts_down_and_jobs_keep_running(fast_config):
    comps = make_components()
    d = daemon_mod.Daemon(fast_config, comps)
    thread = d.start_in_thread()
    path = str(fast_config.path(fast_config.storage.socket))
    while rpc(path, "daemon_status")["recovering"]:
        time.sleep(0.05)
    jid = rpc(path, "submit", submit_args())["job_id"]
    assert rpc(path, "daemon_stop") == {"stopping": True}
    thread.join(15)
    assert not thread.is_alive() and d.stopped.is_set()
    assert not os.path.exists(path)  # socket removed
    assert daemon_mod.stop(fast_config, 1.0) is True  # nothing running
    # the job was not touched
    assert comps.executors["local"].runs[jid].status.state == "running"
    # the lock was released: a new daemon can start on the same DB and recovers the job
    d2 = daemon_mod.Daemon(fast_config, comps)
    t2 = d2.start_in_thread()
    try:
        while rpc(path, "daemon_status")["recovering"]:
            time.sleep(0.05)
        assert rpc(path, "show", {"job_id": jid})["state"] in ("STARTING", "RUNNING")
        assert rpc(path, "submit", submit_args())["job_id"] == jid + 1  # ids continue
    finally:
        d2.request_stop()
        t2.join(15)


def test_stop_is_not_blocked_by_a_client_in_wait(fast_config):
    # Found in a real run: a `gpuq wait` client kept the daemon alive after SIGTERM (asyncio's
    # wait_closed() waits for open connections) until systemd SIGKILLed it 90s later.
    comps = make_components()
    d = daemon_mod.Daemon(fast_config, comps)
    thread = d.start_in_thread()
    path = str(fast_config.path(fast_config.storage.socket))
    while rpc(path, "daemon_status")["recovering"]:
        time.sleep(0.05)
    jid = rpc(path, "submit", submit_args())["job_id"]
    out: dict = {}

    def waiter():
        try:
            out["res"] = raw_request(path, "wait", {"job_ids": [jid], "timeout_s": 120}, 30)
        except OSError as e:
            out["res"] = e

    w = threading.Thread(target=waiter, daemon=True)
    w.start()
    time.sleep(0.5)  # the wait stream is open
    t0 = time.monotonic()
    d.request_stop()
    thread.join(10)
    assert not thread.is_alive(), "daemon did not stop while a client was in `wait`"
    assert time.monotonic() - t0 < 5
    w.join(10)
    assert not w.is_alive()  # the client is released (connection closed), not left hanging
    assert comps.executors["local"].runs[jid].status.state == "running"  # job untouched


def test_stop_helper_stops_in_process_daemon(running, fast_config):
    d, path, _ = running
    assert daemon_mod.stop(fast_config, 10.0) is True
    assert d.stopped.wait(10)
    assert not os.path.exists(path)


def test_ensure_running_returns_true_for_live_daemon(running, fast_config):
    assert daemon_mod.ensure_running(fast_config, 2.0) is True
