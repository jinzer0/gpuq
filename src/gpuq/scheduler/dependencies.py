"""``--after-ok`` dependency handling (PLAN §9.3, §11).

BLOCKED jobs
    * any dependency FAILED / OOM / CANCELLED / DEPENDENCY_FAILED -> ``DEPENDENCY_FAILED``
    * every dependency COMPLETED -> ``PENDING`` (never placed in the same round)
    * a dependency missing from ``dependency_states`` -> stays BLOCKED (explained)
    * otherwise stays BLOCKED, waiting.

PENDING jobs with ``after_ok``
    Host pinning: the job must run on the host its dependencies ran on
    (``dependency_hosts``). Dependencies on different hosts -> not placeable. A
    dependency without a known host adds no constraint. As a defensive measure, a
    PENDING job whose dependency is known and not COMPLETED is not placeable either
    (the engine cannot move PENDING -> DEPENDENCY_FAILED; that is the daemon's call).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gpuq.contracts.models import Job, JobState, SchedulerInput, StateChange

FAILED_DEP_STATES: frozenset[JobState] = frozenset(
    {JobState.FAILED, JobState.OOM, JobState.CANCELLED, JobState.DEPENDENCY_FAILED}
)


@dataclass(frozen=True)
class DependencyResult:
    state_changes: tuple[StateChange, ...] = ()
    placeable: tuple[Job, ...] = ()  # PENDING jobs, sorted by id
    pinned_host: dict[int, str] = field(default_factory=dict)
    hard_block: dict[int, str] = field(default_factory=dict)  # PENDING but not placeable
    # BLOCKED jobs that stay BLOCKED: job id -> (summary, notes)
    blocked: dict[int, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    # BLOCKED jobs moving to PENDING / DEPENDENCY_FAILED this round: job id -> state change
    changed: dict[int, StateChange] = field(default_factory=dict)


def _dep_label(dep: int, state: JobState | None) -> str:
    return f"job {dep} ({state.value})" if state is not None else f"job {dep} (unknown)"


def resolve_dependencies(inp: SchedulerInput) -> DependencyResult:
    changes: list[StateChange] = []
    placeable: list[Job] = []
    pinned: dict[int, str] = {}
    hard: dict[int, str] = {}
    blocked: dict[int, tuple[str, tuple[str, ...]]] = {}

    for job in sorted(inp.waiting_jobs, key=lambda j: j.id):
        deps = job.spec.after_ok
        states = {d: inp.dependency_states.get(d) for d in deps}
        failed = [d for d in deps if states[d] in FAILED_DEP_STATES]
        missing = [d for d in deps if states[d] is None]
        waiting = [d for d in deps if states[d] is not None and states[d] != JobState.COMPLETED]
        waiting = [d for d in waiting if d not in failed]

        if job.state == JobState.BLOCKED:
            if failed:
                d = failed[0]
                reason = f"dependency job {d} is {inp.dependency_states[d]}"
                changes.append(StateChange(job.id, JobState.DEPENDENCY_FAILED, reason))
            elif missing:
                labels = ", ".join(f"job {d}" for d in missing)
                blocked[job.id] = (
                    f"blocked: dependency state unknown ({labels})",
                    (f"dependency {labels} not found in the job table; staying BLOCKED",),
                )
            elif waiting:
                labels = ", ".join(_dep_label(d, states[d]) for d in waiting)
                notes = tuple(f"waiting for job {d}" for d in waiting)
                blocked[job.id] = (f"waiting for dependencies: {labels}", notes)
            elif deps:
                changes.append(
                    StateChange(job.id, JobState.PENDING, "all --after-ok dependencies completed")
                )
            else:
                blocked[job.id] = (
                    "blocked: no dependencies listed (waiting for environment/release)",
                    (),
                )
            continue

        if job.state != JobState.PENDING:
            continue  # only PENDING jobs are placeable; ignore anything else

        placeable.append(job)
        if failed or waiting:
            bad = failed + waiting
            labels = ", ".join(_dep_label(d, states[d]) for d in bad)
            hard[job.id] = f"dependencies not satisfied: {labels}"
            continue
        hosts = sorted({inp.dependency_hosts[d] for d in deps if d in inp.dependency_hosts})
        if len(hosts) > 1:
            hard[job.id] = (
                "dependencies ran on different hosts "
                f"({', '.join(hosts)}); --after-ok pins a job to one host"
            )
        elif len(hosts) == 1:
            pinned[job.id] = hosts[0]

    return DependencyResult(
        state_changes=tuple(changes),
        placeable=tuple(placeable),
        pinned_host=pinned,
        hard_block=hard,
        blocked=blocked,
        changed={c.job_id: c for c in changes},
    )
