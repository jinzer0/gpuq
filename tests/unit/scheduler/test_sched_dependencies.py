from __future__ import annotations

from sched_helpers import blocked_job, gpu, inp, job, placed

from gpuq.contracts.models import JobState
from gpuq.scheduler.dependencies import resolve_dependencies
from gpuq.scheduler.engine import CpSatEngine

S = JobState


def test_all_deps_completed_moves_to_pending_without_placement():
    i = inp(
        [gpu()],
        [blocked_job(5, [1, 2])],
        dependency_states={1: S.COMPLETED, 2: S.COMPLETED},
    )
    out = CpSatEngine().plan(i)
    assert [(c.job_id, c.new_state) for c in out.state_changes] == [(5, S.PENDING)]
    assert out.placements == ()
    assert 5 in out.explanations


def test_failed_dep_states_cause_dependency_failed():
    for bad in (S.FAILED, S.OOM, S.CANCELLED, S.DEPENDENCY_FAILED):
        i = inp(
            [gpu()],
            [blocked_job(5, [1, 2])],
            dependency_states={1: S.COMPLETED, 2: bad},
        )
        r = resolve_dependencies(i)
        (c,) = r.state_changes
        assert c.new_state == S.DEPENDENCY_FAILED
        assert "job 2" in c.reason and bad.value in c.reason


def test_failure_wins_over_running_and_missing():
    i = inp(
        [gpu()],
        [blocked_job(5, [1, 2, 3])],
        dependency_states={1: S.RUNNING, 2: S.FAILED},
    )
    (c,) = resolve_dependencies(i).state_changes
    assert c.new_state == S.DEPENDENCY_FAILED


def test_waiting_dependency_stays_blocked_with_note():
    i = inp([gpu()], [blocked_job(5, [1001])], dependency_states={1001: S.RUNNING})
    out = CpSatEngine().plan(i)
    assert out.state_changes == ()
    ex = out.explanations[5]
    assert ex.state == S.BLOCKED
    assert "waiting for job 1001" in ex.notes
    assert "1001" in ex.summary


def test_missing_dependency_stays_blocked_with_note():
    i = inp([gpu()], [blocked_job(5, [77])], dependency_states={})
    out = CpSatEngine().plan(i)
    assert out.state_changes == ()
    assert out.placements == ()
    assert "77" in out.explanations[5].summary
    assert "not found" in out.explanations[5].notes[0]


def test_blocked_jobs_are_never_placed():
    i = inp([gpu()], [blocked_job(5, [1])], dependency_states={1: S.RUNNING})
    assert placed(CpSatEngine().plan(i)) == {}


def test_after_ok_job_pinned_to_dependency_host():
    gpus = [gpu("local", 1), gpu("rtx", 0)]
    i = inp(
        gpus,
        [job(5, after_ok=[1])],
        dependency_states={1: S.COMPLETED},
        dependency_hosts={1: "rtx"},
        project_hosts={"proj": frozenset({"local", "rtx"})},
    )
    out = CpSatEngine().plan(i)
    assert placed(out) == {5: ("rtx:0",)}


def test_after_ok_pin_unreachable_host_waits_and_explains():
    gpus = [gpu("local", 1), gpu("rtx", 0)]
    i = inp(
        gpus,
        [job(5, after_ok=[1])],
        dependency_states={1: S.COMPLETED},
        dependency_hosts={1: "rtx"},
        project_hosts={"proj": frozenset({"local"})},  # rtx not enabled
    )
    out = CpSatEngine().plan(i)
    assert out.placements == ()
    reasons = {s.gpu.host: s.reason for s in out.explanations[5].gpus}
    assert "dependencies ran on host 'rtx'" in reasons["local"]
    assert "not enabled" in reasons["rtx"]


def test_dependencies_on_different_hosts_not_placeable():
    gpus = [gpu("local", 1), gpu("rtx", 0)]
    i = inp(
        gpus,
        [job(5, after_ok=[1, 2])],
        dependency_states={1: S.COMPLETED, 2: S.COMPLETED},
        dependency_hosts={1: "rtx", 2: "local"},
        project_hosts={"proj": frozenset({"local", "rtx"})},
    )
    out = CpSatEngine().plan(i)
    assert out.placements == ()
    assert "different hosts" in out.explanations[5].summary


def test_job_pin_conflicting_with_dependency_host_not_placeable():
    gpus = [gpu("local", 1), gpu("rtx", 0)]
    i = inp(
        gpus,
        [job(5, after_ok=[1], host="local")],
        dependency_states={1: S.COMPLETED},
        dependency_hosts={1: "rtx"},
        project_hosts={"proj": frozenset({"local", "rtx"})},
    )
    assert CpSatEngine().plan(i).placements == ()


def test_pending_job_with_unfinished_known_dependency_not_placed():
    i = inp([gpu()], [job(5, after_ok=[1])], dependency_states={1: S.RUNNING})
    out = CpSatEngine().plan(i)
    assert out.placements == ()
    assert "job 1" in out.explanations[5].summary


def test_blocked_without_dependencies_stays_blocked():
    i = inp([gpu()], [blocked_job(5, [])])
    out = CpSatEngine().plan(i)
    assert out.state_changes == ()
    assert out.explanations[5].state == S.BLOCKED


def test_state_changes_sorted_by_job_id():
    i = inp(
        [gpu()],
        [blocked_job(9, [1]), blocked_job(3, [1]), blocked_job(6, [2])],
        dependency_states={1: S.COMPLETED, 2: S.FAILED},
    )
    assert [c.job_id for c in resolve_dependencies(i).state_changes] == [3, 6, 9]
