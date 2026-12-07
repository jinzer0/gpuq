"""Shared helpers for the daemon tests: a JobManager wired to the fakes, plus IPC clients."""

from __future__ import annotations

import json
import socket
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fakes import FakeClock, FakeEngine, FakeExecutor, FakeGpuBackend, make_snapshot  # noqa: I001

from gpuq.config import Config
from gpuq.contracts import ipc
from gpuq.contracts.models import (
    Job,
    JobState,
    ProcInfo,
    SchedulerInput,
    SchedulerOutput,
    StateChange,
)
from gpuq.core import submit as submit_mod
from gpuq.core.components import Components
from gpuq.core.handlers import Ctx, Handlers
from gpuq.core.manager import JobManager
from gpuq.database import Database

TOTAL = 183_359
GIB = 1024


class RotatingExecutor(FakeExecutor):
    """FakeExecutor that models the wiring's job-dir rotation: launching a job whose previous
    run has finished starts a NEW run (the daemon never calls cleanup for retries)."""

    def launch(self, job, gpus, env):
        run = self.runs.get(job.id)
        if run is not None and run.status.state == "exited":
            del self.runs[job.id]
        return super().launch(job, gpus, env)


class SpyEngine(FakeEngine):
    """FakeEngine that records the inputs it was called with."""

    def __init__(self) -> None:
        self.inputs: list[SchedulerInput] = []
        self.fail = False

    def plan(self, inp: SchedulerInput) -> SchedulerOutput:
        self.inputs.append(inp)
        if self.fail:
            raise RuntimeError("engine boom")
        return super().plan(inp)


class DependencyEngine(SpyEngine):
    """FakeEngine + the dependency state changes the real engine emits."""

    def plan(self, inp: SchedulerInput) -> SchedulerOutput:
        out = super().plan(inp)
        changes = []
        bad = (JobState.FAILED, JobState.OOM, JobState.CANCELLED, JobState.DEPENDENCY_FAILED)
        for job in inp.waiting_jobs:
            if job.state != JobState.BLOCKED:
                continue
            states = [inp.dependency_states.get(d) for d in job.spec.after_ok]
            if any(s in bad for s in states):
                changes.append(StateChange(job.id, JobState.DEPENDENCY_FAILED, "dependency failed"))
            elif all(s == JobState.COMPLETED for s in states):
                changes.append(StateChange(job.id, JobState.PENDING, "dependencies satisfied"))
        return replace(out, state_changes=tuple(changes))


@dataclass
class Env:
    config: Config
    clock: FakeClock
    db: Database
    engine: SpyEngine
    local: FakeGpuBackend
    remote: FakeGpuBackend
    ex_local: FakeExecutor
    ex_remote: FakeExecutor
    mgr: JobManager
    handlers: Handlers
    stops: list[int] = field(default_factory=list)

    # ---- driving
    def tick(self, advance: float = 0.0) -> None:
        if advance:
            self.clock.advance(advance)
        self.mgr.tick(force_poll=True)

    def submit(self, **over: Any) -> dict:
        args: dict[str, Any] = {
            "command": ["python", "train.py"],
            "cwd": "/tmp",
            "env": {},
            "project": "proj",
            "vram_mib": 10 * GIB,
        }
        args.update(over)
        return dict(submit_mod.submit(self.mgr, args))

    def job(self, job_id: int) -> Job:
        j = self.db.get_job(job_id)
        assert j is not None
        return j

    def state(self, job_id: int) -> str:
        return self.job(job_id).state.value

    def call(self, cmd: str, **args: Any) -> Any:
        """Dispatch a command; streaming commands return (events, final_data)."""
        res = self.handlers.dispatch(cmd, args, Ctx())
        if hasattr(res, "send"):
            events = []
            try:
                while True:
                    events.append(next(res))
            except StopIteration as stop:
                return events, stop.value
        return res

    def set_usage(self, job_id: int, mib: int, index: int = 1, host: str = "local") -> None:
        """Make the backend report ``mib`` used by the job's process on the GPU."""
        ex = self.ex_local if host == "local" else self.ex_remote
        backend = self.local if host == "local" else self.remote
        pid = ex.runs[job_id].pids[0]
        backend.snapshots = [
            make_snapshot(host, s.ref.index, s.total_mib, mib, s.model, [ProcInfo(pid, mib)])
            if s.ref.index == index
            else s
            for s in backend.snapshots
        ]

    def reservations(self, job_id: int | None = None) -> list:
        rs = self.db.active_reservations()
        return [r for r in rs if job_id is None or r.job_id == job_id]


def make_env(
    config: Config,
    tmp_path: Path,
    engine: SpyEngine | None = None,
    db_name: str = "test.db",
    first_tick: bool = True,
) -> Env:
    clock = FakeClock()
    engine = engine or SpyEngine()
    local = FakeGpuBackend(
        "local", [make_snapshot("local", 1, TOTAL), make_snapshot("local", 2, TOTAL)]
    )
    remote = FakeGpuBackend("rtx5090", [make_snapshot("rtx5090", 0, 32_607, model="RTX5090")])
    ex_local, ex_remote = RotatingExecutor("local"), RotatingExecutor("rtx5090")
    db = Database(tmp_path / db_name)
    comps = Components(
        engine=engine,
        backends={"local": local, "rtx5090": remote},
        executors={"local": ex_local, "rtx5090": ex_remote},
    )
    mgr = JobManager(config, comps, db, clock)
    stops: list[int] = []
    handlers = Handlers(mgr, lambda: stops.append(1))
    env = Env(config, clock, db, engine, local, remote, ex_local, ex_remote, mgr, handlers, stops)
    if first_tick:
        env.tick()
    return env


def restart(env: Env, engine: SpyEngine | None = None) -> Env:
    """Simulate a daemon restart: new manager on the same DB, same fake executors/GPUs."""
    comps = Components(
        engine=engine or env.engine,
        backends={"local": env.local, "rtx5090": env.remote},
        executors={"local": env.ex_local, "rtx5090": env.ex_remote},
    )
    mgr = JobManager(env.config, comps, env.db, env.clock)
    handlers = Handlers(mgr, lambda: env.stops.append(1))
    return replace(env, mgr=mgr, handlers=handlers, engine=engine or env.engine)


# ----------------------------------------------------------------------------- IPC client


def raw_request(
    path: str, cmd: str, args: dict | None = None, timeout: float = 10.0
) -> tuple[list[dict], dict]:
    """Send one request; return (stream events, final message)."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(path)
    try:
        ipc.send(s, ipc.make_request(cmd, args))
        events: list[dict] = []
        for msg in ipc.iter_messages(s):
            if msg.get("done"):
                return events, msg
            events.append(msg["event"])
        raise AssertionError("connection closed without a final message")
    finally:
        s.close()


def rpc(path: str, cmd: str, args: dict | None = None) -> dict:
    _events, final = raw_request(path, cmd, args)
    return ipc.raise_if_error(final)


def raw_lines(path: str, payload: bytes, timeout: float = 5.0) -> list[dict]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(path)
    try:
        s.sendall(payload)
        s.shutdown(socket.SHUT_WR)
        buf = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        return [json.loads(x) for x in buf.splitlines() if x.strip()]
    finally:
        s.close()
