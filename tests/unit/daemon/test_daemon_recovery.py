"""Restart recovery (PLAN §15.4): every non-terminal active job is reconciled before any new
placement; reservations are released only on definite evidence."""

from __future__ import annotations

from daemon_harness import GIB, restart

from gpuq.contracts.models import ExecStatus, GpuRef, JobState


def test_no_placement_while_recovering_reads_allowed(env):
    a = env.submit()["job_id"]
    e2 = restart(env)
    assert e2.mgr.recovering is True
    pending = e2.submit(vram_mib=5 * GIB)  # accepted and queued, never placed yet
    assert pending["state"] == "PENDING" and "recovering" in pending["queued_reason"]
    e2.mgr.request_pass()
    assert e2.state(pending["job_id"]) == "PENDING"
    assert e2.call("status")["daemon"]["recovering"] is True
    assert e2.call("show", job_id=a)["state"] == "STARTING"  # reads work
    e2.tick()
    assert e2.mgr.recovering is False
    assert e2.state(pending["job_id"]) == "STARTING"  # placement resumed
    assert any(e["type"] == "recovery" for e in e2.db.events(a))


def test_running_job_is_kept(env):
    a = env.submit()["job_id"]
    env.tick(40)
    assert env.state(a) == "RUNNING"
    e2 = restart(env)
    e2.tick()
    assert e2.state(a) == "RUNNING" and len(e2.reservations(a)) == 1
    assert e2.ex_local.launch_calls == [a]  # not relaunched


def test_exited_job_is_finalized_normally(env):
    a = env.submit(name="ok")["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 7 * GIB, index=idx)
    env.tick(2)
    env.ex_local.finish(a, 0)
    e2 = restart(env)  # daemon was down when the job ended
    e2.tick()
    assert e2.state(a) == "COMPLETED" and e2.reservations() == []
    # peak seen before the restart is stored with the reservation and survives it
    assert e2.job(a).observed_peak_mib == 7 * GIB
    assert e2.call("profiles")["profiles"][0]["peak_vram_mib"] == 7 * GIB


def test_exited_oom_job_is_retried_after_recovery(env):
    a = env.submit(name="o", vram_mib=10 * GIB)["job_id"]
    env.ex_local.finish(a, 1, ["CUDA out of memory"])
    e2 = restart(env)
    e2.tick()
    j = e2.job(a)
    assert j.retry_count == 1 and j.state in (JobState.PENDING, JobState.STARTING)


def test_gone_job_fails_and_releases(env):
    a = env.submit()["job_id"]
    env.tick(40)
    env.ex_local.set_gone(a, "boot_id changed (reboot)")
    e2 = restart(env)
    e2.tick()
    j = e2.job(a)
    assert j.state == JobState.FAILED and "boot_id changed" in j.failure_reason
    assert e2.reservations() == []


def test_unknown_job_keeps_reservation_and_flags(env):
    a = env.submit()["job_id"]
    env.tick(40)
    env.ex_local.set_unknown(a, "unreadable meta")
    e2 = restart(env)
    e2.tick()
    j = e2.job(a)
    assert j.state == JobState.RUNNING and j.state_uncertain
    assert len(e2.reservations(a)) == 1
    assert e2.mgr.recovering is False


def test_unreachable_remote_host_is_flagged_and_rechecked_each_tick(env):
    a = env.submit(project="remote-ok", host="rtx5090", vram_mib=10 * GIB)["job_id"]
    env.tick(40)
    env.remote.unreachable = True
    e2 = restart(env)
    e2.tick()
    assert e2.job(a).host_unreachable is True and len(e2.reservations(a)) == 1
    assert e2.mgr.recovering is False  # recovery does not hang on an unreachable host
    e2.remote.unreachable = False
    e2.ex_remote.finish(a, 0)
    e2.tick()
    assert e2.state(a) == "COMPLETED"  # resolved once the host is back
    assert e2.reservations() == []


def _reserved_job(env):
    env.engine.fail = True
    a = env.submit(vram_mib=10 * GIB)["job_id"]
    env.engine.fail = False
    env.db.reserve(a, [GpuRef("local", 1)], env.job(a).reserved_mib_per_gpu, env.clock())
    assert env.state(a) == "RESERVED"
    return a


def test_reserved_never_launched_goes_back_to_pending_then_placed(env):
    a = _reserved_job(env)
    e2 = restart(env)
    e2.tick()
    evs = [(e["type"], e["message"]) for e in e2.db.events(a)]
    assert any(t == "deferred" and "re-queued" in (m or "") for t, m in evs)
    assert e2.state(a) == "STARTING"  # placed afresh after recovery
    assert len(e2.reservations(a)) == 1 and e2.ex_local.launch_calls == [a]


def test_reserved_but_launched_becomes_starting(env):
    a = _reserved_job(env)
    job = env.job(a)
    env.ex_local.launch(job, [GpuRef("local", 1)], {})  # the launch happened before the crash
    e2 = restart(env)
    e2.tick()
    assert e2.state(a) in ("STARTING", "RUNNING")
    assert e2.ex_local.launch_calls == [a]  # not launched twice


def test_reserved_unknown_stays_reserved_and_flagged(env):
    a = _reserved_job(env)
    env.ex_local.launch(env.job(a), [GpuRef("local", 1)], {})
    env.ex_local.set_unknown(a)
    e2 = restart(env)
    e2.tick()
    j = e2.job(a)
    assert j.state == JobState.RESERVED and j.state_uncertain and len(e2.reservations(a)) == 1


def test_recovery_keeps_reservation_protecting_space(env):
    """An uncertain job's reservation still counts: nothing is placed on top of it."""
    big = 150 * GIB
    a = env.submit(vram_mib=big)["job_id"]
    b = env.submit(vram_mib=big)["job_id"]
    env.ex_local.set_unknown(a)
    env.ex_local.set_unknown(b)
    e2 = restart(env)
    e2.tick()
    c = e2.submit(vram_mib=big)
    assert c["state"] == "PENDING" and e2.state(a) == "STARTING"


def test_terminal_jobs_untouched_by_recovery(env):
    a = env.submit()["job_id"]
    env.ex_local.finish(a, 0)
    env.tick()
    before = env.job(a)
    e2 = restart(env)
    e2.tick()
    assert e2.job(a) == before
    _ = ExecStatus
