"""Shared test doubles for the contracts (owned by the coordinator; workers must not edit).

Workers may subclass or compose these in their own test files.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import (
    ExecStatus,
    GpuRef,
    GpuSnapshot,
    Job,
    JobSpec,
    JobState,
    LaunchResult,
    LogChunk,
    Placement,
    ProcInfo,
    SchedulerInput,
    SchedulerOutput,
    compute_reserved_mib,
)

# --------------------------------------------------------------------------- builders


def make_snapshot(
    host: str = "local",
    index: int = 1,
    total_mib: int = 183_359,
    used_mib: int = 0,
    model: str = "B200",
    processes: Sequence[ProcInfo] = (),
    ok: bool = True,
    ts: float = 0.0,
) -> GpuSnapshot:
    return GpuSnapshot(
        ref=GpuRef(host, index),
        uuid=f"GPU-fake-{host}-{index}",
        model=model,
        total_mib=total_mib,
        used_mib=used_mib,
        free_mib=total_mib - used_mib,
        processes=tuple(processes),
        ok=ok,
        ts=ts,
        error=None if ok else "query failed",
    )


_ids = itertools.count(1)


def make_job(
    job_id: int | None = None,
    peak_mib: int = 10_240,
    margin: float = 0.10,
    gpus: int = 1,
    project: str = "proj",
    state: JobState = JobState.PENDING,
    submitted_at: float = 0.0,
    after_ok: Sequence[int] = (),
    host: str | None = None,
    urgent: bool = False,
    command: Sequence[str] = ("python", "train.py"),
    **job_overrides,
) -> Job:
    spec = JobSpec(
        command=tuple(command),
        cwd="/tmp",
        env={},
        project=project,
        gpus=gpus,
        vram_mib=peak_mib,
        margin=margin,
        host=host,
        after_ok=tuple(after_ok),
        urgent=urgent,
    )
    job = Job(
        id=job_id if job_id is not None else next(_ids),
        spec=spec,
        state=state,
        submitted_at=submitted_at,
        estimated_peak_mib=peak_mib,
        margin=margin,
        reserved_mib_per_gpu=compute_reserved_mib(peak_mib, margin),
        pending_since=submitted_at,
        urgent=urgent,
    )
    return replace(job, **job_overrides) if job_overrides else job


# --------------------------------------------------------------------------- clock


@dataclass
class FakeClock:
    t: float = 1_000_000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t


# --------------------------------------------------------------------------- GPU backend


@dataclass
class FakeGpuBackend:
    host: str = "local"
    snapshots: list[GpuSnapshot] = field(default_factory=list)
    unreachable: bool = False

    def snapshot(self) -> list[GpuSnapshot]:
        if self.unreachable:
            raise GpuqError(ErrorCode.HOST_UNREACHABLE, f"{self.host} unreachable")
        return list(self.snapshots)


# --------------------------------------------------------------------------- executor


@dataclass
class _FakeRun:
    job: Job
    gpus: tuple[GpuRef, ...]
    env: dict[str, str]
    status: ExecStatus
    stdout: list[str] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)
    pids: tuple[int, ...] = ()


class FakeExecutor:
    """In-memory executor. Tests drive outcomes with ``finish``/``set_unknown``."""

    def __init__(self, host: str = "local") -> None:
        self.host = host
        self.runs: dict[int, _FakeRun] = {}
        self.launch_calls: list[int] = []
        self.fail_launch: set[int] = set()
        self._pid = itertools.count(10_000)

    def launch(self, job: Job, gpus: Sequence[GpuRef], env: dict[str, str]) -> LaunchResult:
        self.launch_calls.append(job.id)
        if job.id in self.fail_launch:
            raise GpuqError(ErrorCode.LAUNCH_FAILED, f"fake launch failure for job {job.id}")
        if job.id not in self.runs:
            pid = next(self._pid)
            self.runs[job.id] = _FakeRun(
                job, tuple(gpus), dict(env), ExecStatus("running"), pids=(pid,)
            )
        run = self.runs[job.id]
        return LaunchResult(pid=run.pids[0], start_time=1, boot_id="fake-boot", launched_at=0.0)

    def finish(self, job_id: int, exit_code: int = 0, stderr: Sequence[str] = ()) -> None:
        run = self.runs[job_id]
        run.stderr.extend(stderr)
        run.status = ExecStatus("exited", exit_code=exit_code)

    def set_unknown(self, job_id: int, reason: str = "host unreachable") -> None:
        self.runs[job_id].status = ExecStatus("unknown", reason=reason)

    def set_gone(self, job_id: int, reason: str = "boot_id changed") -> None:
        self.runs[job_id].status = ExecStatus("gone", reason=reason)

    def status(self, job_id: int) -> ExecStatus:
        run = self.runs.get(job_id)
        return run.status if run else ExecStatus("gone", reason="never launched")

    def cancel(self, job_id: int, grace_s: float = 10.0) -> bool:
        run = self.runs.get(job_id)
        if run and run.status.state == "running":
            run.status = ExecStatus("exited", exit_code=None, signal=15)
        return True

    def read_logs(self, job_id, stream="stdout", tail=50, grep=None, raw=False) -> LogChunk:
        run = self.runs.get(job_id)
        lines = list((run.stdout if stream == "stdout" else run.stderr) if run else [])
        if grep:
            lines = [ln for ln in lines if grep in ln]
        omitted = 0
        if tail is not None and len(lines) > tail:
            omitted = len(lines) - tail
            lines = lines[-tail:]
        return LogChunk(tuple(lines), truncated_lines=omitted)

    def attribute_processes(self, procs: Sequence[ProcInfo]) -> list[ProcInfo]:
        by_pid = {pid: jid for jid, r in self.runs.items() for pid in r.pids}
        return [replace(p, job_id=by_pid.get(p.pid, p.job_id)) for p in procs]

    def cleanup(self, job_id: int) -> None:
        self.runs.pop(job_id, None)


# --------------------------------------------------------------------------- engine


class FakeEngine:
    """Greedy first-fit by job id. Single-GPU and same-host multi-GPU. No drain/stagger.
    Only for testing components that consume an Engine (daemon, CLI)."""

    def plan(self, inp: SchedulerInput) -> SchedulerOutput:
        free: dict[GpuRef, int] = {}
        for g in inp.gpus:
            if not g.ok:
                continue
            pending = sum(
                max(0, r.reserved_mib - (r.current_mib if r.attribution_reliable else 0))
                for r in inp.active_reservations
                if r.gpu == g.ref
            )
            buf = inp.safety_buffer_mib.get(g.ref.host, 0)
            free[g.ref] = max(0, g.free_mib - pending - buf)
        placements = []
        for job in sorted(inp.waiting_jobs, key=lambda j: j.id):
            if job.state != JobState.PENDING:
                continue
            allowed = inp.project_hosts.get(job.spec.project, frozenset({"local"}))
            need = job.reserved_mib_per_gpu
            by_host: dict[str, list[GpuRef]] = {}
            for ref, f in sorted(free.items()):
                if ref.host in allowed and (job.spec.host in (None, ref.host)) and f >= need:
                    by_host.setdefault(ref.host, []).append(ref)
            for _host, refs in sorted(by_host.items()):
                if len(refs) >= job.spec.gpus:
                    chosen = tuple(refs[: job.spec.gpus])
                    for r in chosen:
                        free[r] -= need
                    placements.append(Placement(job.id, chosen, need))
                    break
        return SchedulerOutput(tuple(placements), (), (), {}, solver="bfd")


# The hosts the test suite is written against (gpuq has no built-in hosts): two local B200s
# at physical indices 1 and 2 and one RTX 5090 on an ssh host. UUIDs are fake.
TEST_HOSTS = {
    "local": {
        "type": "local",
        "safety_buffer_mib": 2048,
        "gpus": [
            {
                "physical_index": 1,
                "model": "B200",
                "uuid": "GPU-00000000-0000-4000-8000-000000000001",
            },
            {
                "physical_index": 2,
                "model": "B200",
                "uuid": "GPU-00000000-0000-4000-8000-000000000002",
            },
        ],
    },
    "rtx5090": {
        "type": "ssh",
        "hostname": "rtx5090",
        "safety_buffer_mib": 1024,
        "gpus": [{"physical_index": 0, "model": "RTX5090"}],
    },
}
