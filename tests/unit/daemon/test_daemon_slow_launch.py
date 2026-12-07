"""A slow job start (shim waiting up to ~5 min) runs off the tick thread: the daemon keeps
serving and scheduling, the reservation is held, and the job is never launched twice."""

from __future__ import annotations

import threading
import time

import pytest
from daemon_harness import GIB

from gpuq.core import manager as manager_mod


class _Gate:
    """Wraps an executor's launch so it blocks until released."""

    def __init__(self, ex) -> None:
        self.inner_launch = ex.launch
        self.release = threading.Event()
        self.entered = threading.Event()
        ex.launch = self.launch

    def launch(self, job, gpus, env):
        self.entered.set()
        assert self.release.wait(10)
        return self.inner_launch(job, gpus, env)


@pytest.fixture(autouse=True)
def short_inline_wait(monkeypatch):
    monkeypatch.setattr(manager_mod, "LAUNCH_INLINE_WAIT_S", 0.05)


def _wait_done(env, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while job_id in env.mgr._launching and not env.mgr._launching[job_id][0].done():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_slow_launch_does_not_block_and_is_applied_later(env):
    gate = _Gate(env.ex_local)
    t0 = time.monotonic()
    res = env.submit(vram_mib=40 * GIB)
    assert time.monotonic() - t0 < 2.0
    jid = res["job_id"]
    assert gate.entered.wait(2)
    assert env.state(jid) == "RESERVED" and len(env.reservations(jid)) == 1

    # ticks while the launch is in flight: no re-placement, no requeue, other jobs still placed
    other = env.submit(vram_mib=10 * GIB)["job_id"]
    env.tick(5)
    env.tick(5)
    assert env.state(jid) == "RESERVED"
    assert env.ex_local.launch_calls.count(jid) == 0  # still blocked inside launch
    assert other in env.mgr._launching or env.state(other) in ("STARTING", "RESERVED")

    gate.release.set()
    _wait_done(env, jid)
    env.tick(1)
    assert env.state(jid) == "STARTING"
    assert env.ex_local.launch_calls.count(jid) == 1
    assert jid not in env.mgr._launching


def test_cancel_during_slow_launch_cancels_after_start(env):
    gate = _Gate(env.ex_local)
    jid = env.submit(vram_mib=40 * GIB)["job_id"]
    assert gate.entered.wait(2)
    assert env.call("cancel", job_id=jid) is not None
    assert env.state(jid) == "RESERVED"  # held until the launch outcome is known
    gate.release.set()
    _wait_done(env, jid)
    env.tick(1)
    env.tick(1)
    assert env.state(jid) == "CANCELLED"
    assert env.reservations(jid) == []


def test_slow_launch_failure_fails_job(env):
    gate = _Gate(env.ex_local)
    jid = env.submit(vram_mib=40 * GIB)["job_id"]
    env.ex_local.fail_launch.add(jid)
    assert gate.entered.wait(2)
    gate.release.set()
    _wait_done(env, jid)
    env.tick(1)
    assert env.state(jid) == "FAILED"
    assert env.reservations(jid) == []
