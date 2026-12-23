"""Submit -> placement -> launch -> finish -> release -> next job, OOM retry, profiles,
dependencies, uncertain/gone/unreachable handling."""

from __future__ import annotations

import pytest
from daemon_harness import GIB, DependencyEngine, SpyEngine, make_env

from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import GpuRef, JobState

BIG = 150 * GIB  # reserved 165G: one per local B200 (total ~179G)


def finish(env, job_id, code=0, stderr=()):
    env.ex_local.finish(job_id, code, stderr)


# ----------------------------------------------------------------------------- basic flow


def test_submit_places_and_launches_immediately(env):
    res = env.submit(name="a", vram_mib=40 * GIB)
    assert res["started"] is True and res["state"] == "STARTING"
    assert res["assigned_gpus"] and res["assigned_gpus"][0].startswith("local:")
    assert (
        res["reserved_vram_mib"] == int(40 * GIB * 1.1) + 1 or res["reserved_vram_mib"] > 40 * GIB
    )
    assert res["queued_reason"] is None and res["duplicate"] is False
    jid = res["job_id"]
    run = env.ex_local.runs[jid]
    assert run.env["CUDA_VISIBLE_DEVICES"] in ("1", "2")
    assert run.env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert run.env["GPUQ_JOB_ID"] == str(jid) and run.env["PYTHONUNBUFFERED"] == "1"
    assert len(env.reservations(jid)) == 1


def test_user_gpu_env_is_overridden(env):
    res = env.submit(env={"CUDA_VISIBLE_DEVICES": "0,3", "NVIDIA_VISIBLE_DEVICES": "all", "X": "1"})
    run = env.ex_local.runs[res["job_id"]]
    assert run.env["CUDA_VISIBLE_DEVICES"] in ("1", "2")
    assert "NVIDIA_VISIBLE_DEVICES" not in run.env and run.env["X"] == "1"


def test_finish_releases_and_places_next_immediately(env):
    a = env.submit(vram_mib=BIG)["job_id"]
    b = env.submit(vram_mib=BIG)["job_id"]
    c = env.submit(vram_mib=BIG)
    assert c["started"] is False and c["state"] == "PENDING"
    assert c["queued_reason"].startswith("queued:") and "no GPU has" in c["queued_reason"]
    env.tick()
    assert env.state(c["job_id"]) == "PENDING"
    finish(env, a, 0)
    env.tick()
    # one tick: finalize a, release its reservation, place c on the freed GPU
    assert env.state(a) == "COMPLETED" and env.job(a).exit_code == 0
    assert env.state(c["job_id"]) == "STARTING"
    assert env.job(c["job_id"]).assigned == env.job(a).assigned
    assert env.reservations(a) == []
    assert env.state(b) in ("STARTING", "RUNNING")


def test_starting_becomes_running_after_vram_or_timeout(env):
    a = env.submit()["job_id"]
    env.tick(5)
    assert env.state(a) == "STARTING"
    env.set_usage(a, 3 * GIB, index=env.job(a).assigned[0].index)
    env.tick(2)
    assert env.state(a) == "RUNNING"
    b = env.submit()["job_id"]
    env.tick(31)
    assert env.state(b) == "RUNNING"


def test_usage_tracking_and_peak(env):
    a = env.submit(vram_mib=40 * GIB)["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 20 * GIB, index=idx)
    env.tick(2)
    r = env.reservations(a)[0]
    assert r.current_mib == 20 * GIB and r.peak_mib == 20 * GIB
    env.set_usage(a, 8 * GIB, index=idx)
    env.tick(2)
    r = env.reservations(a)[0]
    assert r.current_mib == 8 * GIB and r.peak_mib == 20 * GIB
    assert env.job(a).observed_peak_mib == 20 * GIB


def test_startup_info_tracks_vram_changes(env):
    a = env.submit(vram_mib=40 * GIB)["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 5 * GIB, index=idx)
    env.tick(3)
    t_change = env.clock()
    env.tick(10)  # unchanged: last-changed stays
    env.submit(gpus=2, vram_mib=BIG)  # waiting job so the engine is called again
    env.tick(1)
    inp = env.engine.inputs[-1]
    s = [x for x in inp.startups if x.job_id == a][0]
    assert s.vram_last_changed_at == pytest.approx(t_change)
    assert s.gpu == GpuRef("local", idx) and s.launched_at <= t_change


def test_engine_failure_does_not_stop_the_daemon(env):
    env.engine.fail = True
    res = env.submit()
    assert res["state"] == "PENDING"
    env.tick()  # must not raise
    env.engine.fail = False
    env.tick()
    assert env.state(res["job_id"]) == "STARTING"


def test_placement_outside_allowlist_is_rejected(env):
    class Bad(SpyEngine):
        def plan(self, inp):
            out = super().plan(inp)
            from dataclasses import replace

            from gpuq.contracts.models import Placement

            pls = tuple(
                Placement(p.job_id, (GpuRef("local", 0),), p.reserved_mib_per_gpu)
                for p in out.placements
            )
            return replace(out, placements=pls)

    e = make_env(
        env.config, env.db.path and __import__("pathlib").Path(env.db.path).parent, Bad(), "bad.db"
    )
    res = e.submit()
    assert res["started"] is False and e.reservations() == []


def test_recheck_defers_when_fresh_snapshot_disagrees(env):
    # cached snapshot says free; the fresh pre-launch query says GPU 1 and 2 are full
    from fakes import make_snapshot

    env.local.snapshots = [
        make_snapshot("local", 1, used_mib=env.local.snapshots[0].total_mib - 1000),
        make_snapshot("local", 2, used_mib=env.local.snapshots[0].total_mib - 1000),
    ]
    res = env.submit(vram_mib=40 * GIB)  # request_pass uses cached (free) snapshots
    assert res["started"] is False
    j = env.job(res["job_id"])
    assert j.state == JobState.PENDING and env.reservations() == []
    ev = [e["type"] for e in env.db.events(j.id)]
    assert "reserved" in ev and "deferred" in ev


def test_launch_failure_fails_job_and_releases(env):
    env.ex_local.fail_launch.add(1)
    res = env.submit()
    j = env.job(res["job_id"])
    assert j.state == JobState.FAILED and "launch failed" in j.failure_reason
    assert env.reservations() == []


def test_launch_outcome_unknown_keeps_reservation_then_resolves(env):
    from gpuq.contracts.errors import ErrorCode

    orig = env.ex_local.launch

    def boom(job, gpus, e):
        raise GpuqError(ErrorCode.HOST_UNREACHABLE, "ssh timeout")

    env.ex_local.launch = boom
    res = env.submit()
    j = env.job(res["job_id"])
    assert j.state == JobState.RESERVED and j.state_uncertain and len(env.reservations()) == 1
    env.ex_local.launch = orig
    env.tick()  # executor never saw the job -> gone -> back to PENDING -> placed again
    assert env.state(res["job_id"]) == "STARTING"
    assert env.job(res["job_id"]).state_uncertain is False


# ----------------------------------------------------------------------------- uncertain / gone


def test_unknown_status_keeps_reservation_and_flags(env):
    a = env.submit()["job_id"]
    env.tick(40)
    env.ex_local.set_unknown(a)
    env.tick()
    j = env.job(a)
    assert j.state == JobState.RUNNING and j.state_uncertain is True
    assert len(env.reservations(a)) == 1
    # recovers
    from gpuq.contracts.models import ExecStatus

    env.ex_local.runs[a].status = ExecStatus("running")
    env.tick()
    assert env.job(a).state_uncertain is False


def test_gone_releases_reservation_and_fails(env):
    a = env.submit()["job_id"]
    env.tick(40)
    env.ex_local.set_gone(a, "boot_id changed")
    env.tick()
    j = env.job(a)
    assert j.state == JobState.FAILED and "boot_id changed" in j.failure_reason
    assert env.reservations() == []


def test_host_unreachable_flags_jobs_and_stops_placement(env):
    a = env.submit(project="remote-ok", host="rtx5090", vram_mib=10 * GIB)
    assert a["state"] == "STARTING" and a["assigned_gpus"] == ["rtx5090:0"]
    env.remote.unreachable = True
    env.tick(10)
    j = env.job(a["job_id"])
    assert j.host_unreachable is True and j.state == JobState.STARTING
    assert len(env.reservations(j.id)) == 1  # kept
    b = env.submit(project="remote-ok", host="rtx5090", vram_mib=5 * GIB)
    assert b["state"] == "PENDING"  # no placement on the unreachable host
    env.tick()
    assert env.state(b["job_id"]) == "PENDING"
    # local keeps working
    c = env.submit(vram_mib=5 * GIB)
    assert c["started"] is True
    # host returns
    env.remote.unreachable = False
    env.tick(31)
    assert env.job(a["job_id"]).host_unreachable is False
    assert env.state(a["job_id"]) == "RUNNING"


def test_gpu_query_failure_blocks_placement_on_that_gpu(env):
    from fakes import make_snapshot

    env.local.snapshots = [
        make_snapshot("local", 1, ok=False),
        make_snapshot("local", 2, used_mib=0),
    ]
    env.tick()
    a = env.submit(vram_mib=10 * GIB)
    assert a["assigned_gpus"] == ["local:2"]
    b = env.submit(vram_mib=155 * GIB)  # does not fit on local:2 any more, local:1 is not ok
    assert b["started"] is False


# ----------------------------------------------------------------------------- OOM


OOM_ERR = ["Traceback ...", "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"]


def test_oom_auto_retry_with_bigger_reservation(env):
    a = env.submit(vram_mib=20 * GIB)["job_id"]
    before = env.job(a).reserved_mib_per_gpu
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 19 * GIB, index=idx)
    env.tick(2)
    finish(env, a, 1, OOM_ERR)
    env.tick()
    j = env.job(a)
    assert j.retry_count == 1
    assert j.reserved_mib_per_gpu == int(-(-before * 1.25 // 1))
    # relaunched within the same tick (state STARTING again) with a fresh run
    assert j.state == JobState.STARTING
    assert env.ex_local.launch_calls == [a, a]
    types = [e["type"] for e in env.db.events(a)]
    assert "oom_retry" in types
    prof = env.db.list_profiles()
    assert prof == [] or prof[0]["oom_count"] == 1  # no key -> no profile
    # command unchanged
    assert j.spec.command == ("python", "train.py")


def test_second_oom_stays_oom_with_info(env):
    a = env.submit(vram_mib=20 * GIB, name="exp")["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 19 * GIB, index=idx)
    env.tick(2)
    finish(env, a, 1, OOM_ERR)
    env.tick()
    assert env.job(a).retry_count == 1
    env.set_usage(a, 19 * GIB, index=idx)
    env.tick(2)
    finish(env, a, 1, OOM_ERR)
    env.tick()
    j = env.job(a)
    assert j.state == JobState.OOM and j.retry_count == 1
    assert env.reservations() == []
    detail = env.call("show", job_id=a)
    oom = detail["oom"]
    assert oom["detected"] and oom["auto_retried"] is True and oom["retries_left"] == 0
    assert any("out of memory" in x for x in oom["excerpt"])
    assert oom["suggested_retry"].startswith(f"gpuq retry {a} --vram ")
    assert oom["observed_peak_mib"] == 19 * GIB
    assert detail["stderr_tail"]


def test_no_retry_policy(env):
    a = env.submit(vram_mib=20 * GIB, retry={"oom_retry": False})["job_id"]
    finish(env, a, 1, OOM_ERR)
    env.tick()
    j = env.job(a)
    assert j.state == JobState.OOM and j.retry_count == 0
    assert env.call("show", job_id=a)["oom"]["retries_left"] == 0


def test_max_oom_retries_two(env):
    a = env.submit(vram_mib=10 * GIB, retry={"oom_retry": True, "max_oom_retries": 2})["job_id"]
    for expected in (1, 2):
        finish(env, a, 1, OOM_ERR)
        env.tick()
        assert env.job(a).retry_count == expected and env.state(a) == "STARTING"
    finish(env, a, 1, OOM_ERR)
    env.tick()
    assert env.state(a) == "OOM"


def test_oom_retry_skipped_when_reservation_cannot_fit(env):
    a = env.submit(vram_mib=int(150 * GIB))["job_id"]  # reserved 165G; x1.25 = 206G > B200
    finish(env, a, 1, OOM_ERR)
    env.tick()
    assert env.state(a) == "OOM"
    assert "oom_retry_skipped" in [e["type"] for e in env.db.events(a)]


TORCH_OOM = (
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate {tried}. GPU 0 has a total "
    "capacity of 31.37 GiB of which 27.86 GiB is free. Including non-PyTorch memory, this "
    "process has {held} memory in use. Of the allocated memory 3.00 GiB is allocated by PyTorch"
)


def test_oom_needing_more_than_any_gpu_is_not_retried(env):
    # Seen live: a 40G allocation on a 32G GPU was auto-retried with 1.25x and the hint said
    # "gpuq retry --vram 7G". The message gives a lower bound; use it.
    a = env.submit(vram_mib=4 * GIB)["job_id"]
    finish(env, a, 1, ["Traceback ...", TORCH_OOM.format(tried="400.00 GiB", held="3.48 GiB")])
    env.tick()
    assert env.state(a) == "OOM" and env.job(a).retry_count == 0
    assert "oom_retry_skipped" in [e["type"] for e in env.db.events(a)]
    oom = env.call("show", job_id=a)["oom"]
    assert oom["needed_mib"] == int(-(-(403.48 * 1024) // 1))
    assert oom["suggested_retry"] is None
    assert "more than any GPU it may use" in oom["note"]
    summary = env.call("wait", job_ids=[a], timeout_s=0)[1]["results"][0]["summary"]
    assert "more than any GPU it may use" in summary and "retry with" not in summary
    env.mgr.snapshots.clear()  # just restarted: capacities not polled yet (seen live)
    env.mgr.known_total.clear()
    assert env.call("show", job_id=a)["oom"]["suggested_retry"] is None


def test_oom_retry_reserves_at_least_what_the_message_needs(env):
    a = env.submit(vram_mib=10 * GIB)["job_id"]  # reserved 11G; x1.25 = 13.75G
    finish(env, a, 1, [TORCH_OOM.format(tried="20.00 GiB", held="9.00 GiB")])
    env.tick()
    j = env.job(a)
    assert j.retry_count == 1
    assert j.reserved_mib_per_gpu == int(-(-(29 * GIB * (1 + j.margin)) // 1))


def test_oom_needed_mib_parser():
    from gpuq.recovery.oom import needed_mib

    assert needed_mib([TORCH_OOM.format(tried="512.00 MiB", held="1.50 GiB")]) == 2048
    assert needed_mib(["CUDA out of memory. Tried to allocate 2.00 GiB"]) == 2048
    assert needed_mib(["CUBLAS_STATUS_ALLOC_FAILED"]) is None


def test_finished_at_is_the_exit_records_time(env):
    # A job that ended while its host was unreachable is noticed later; its duration must
    # come from the exit record, not from when gpuq saw it (seen live: 3m job shown as 4m).
    from gpuq.contracts.models import ExecStatus

    a = env.submit(vram_mib=4 * GIB)["job_id"]
    env.tick()
    started = env.job(a).started_at
    env.clock.advance(180)
    ended = env.clock()
    env.clock.advance(60)  # noticed a minute later
    env.ex_local.runs[a].status = ExecStatus("exited", exit_code=0, finished_at=ended)
    env.tick()
    j = env.job(a)
    assert j.state == JobState.COMPLETED and j.finished_at == ended
    # clamped against clock skew
    b = env.submit(vram_mib=4 * GIB)["job_id"]
    env.tick()
    env.ex_local.runs[b].status = ExecStatus("exited", exit_code=0, finished_at=started - 999)
    env.tick()
    assert env.job(b).finished_at == env.job(b).started_at


def test_non_oom_failure_is_failed_with_stderr_tail(env):
    a = env.submit()["job_id"]
    finish(env, a, 3, ["ValueError: boom"])
    env.tick()
    j = env.job(a)
    assert j.state == JobState.FAILED and j.exit_code == 3 and j.failure_reason == "exit code 3"
    assert env.call("show", job_id=a)["stderr_tail"] == ["ValueError: boom"]


def test_oom_patterns_are_configurable(env):
    from dataclasses import replace

    env.config = replace(env.config, memory=replace(env.config.memory, oom_patterns=("MYOOM",)))
    env.mgr.config = env.config
    a = env.submit()["job_id"]
    finish(env, a, 1, ["CUDA out of memory"])  # no longer a pattern
    env.tick()
    assert env.state(a) == "FAILED"


# ----------------------------------------------------------------------------- profiles


def test_profile_update_and_vram_auto(env):
    a = env.submit(name="exp1", vram_mib=40 * GIB)["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 30 * GIB, index=idx)
    env.tick(2)
    finish(env, a, 0)
    env.tick()
    rows = env.call("profiles", project="proj")["profiles"]
    assert len(rows) == 1
    p = rows[0]
    assert p["profile_key"] == "exp1" and p["gpu_model"] == "B200" and p["gpu_count"] == 1
    assert p["peak_vram_mib"] == 30 * GIB and p["successful_runs"] == 1
    assert p["oom_peak_vram_mib"] is None
    res = env.submit(name="exp1", vram_mib=None, vram_auto=True)
    assert res["estimated_peak_vram_mib"] == 30 * GIB
    # second successful run: max peak and mean
    b = res["job_id"]
    idx = env.job(b).assigned[0].index
    env.set_usage(b, 34 * GIB, index=idx)
    env.tick(2)
    finish(env, b, 0)
    env.tick()
    p = env.call("profiles", project="proj")["profiles"][0]
    assert p["peak_vram_mib"] == 34 * GIB and p["average_vram_mib"] == 32 * GIB
    assert p["successful_runs"] == 2


def test_no_profile_error_has_hint(env):
    with pytest.raises(GpuqError) as e:
        env.submit(name="never-ran", vram_mib=None, vram_auto=True)
    assert e.value.code == ErrorCode.NO_PROFILE
    assert "--vram" in e.value.hint and "40G" in e.value.hint
    with pytest.raises(GpuqError) as e:
        env.submit(vram_mib=None, vram_auto=True)  # no name / profile key
    assert e.value.code == ErrorCode.NO_PROFILE


def test_profile_key_overrides_name_and_gpu_count_separates(env):
    a = env.submit(name="n", profile_key="shared", vram_mib=20 * GIB)["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 10 * GIB, index=idx)
    env.tick(2)
    finish(env, a, 0)
    env.tick()
    ok = env.submit(name="other", profile_key="shared", vram_mib=None, vram_auto=True)
    assert ok["estimated_peak_vram_mib"] == 10 * GIB
    with pytest.raises(GpuqError):  # different gpu_count -> different profile
        env.submit(name="other", profile_key="shared", gpus=2, vram_mib=None, vram_auto=True)


def test_oom_peak_is_separate_and_feeds_auto(env):
    a = env.submit(name="big", vram_mib=20 * GIB, retry={"oom_retry": False})["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 18 * GIB, index=idx)
    env.tick(2)
    finish(env, a, 1, OOM_ERR)
    env.tick()
    assert env.state(a) == "OOM"
    p = env.call("profiles", project="proj")["profiles"][0]
    assert p["oom_peak_vram_mib"] == 18 * GIB and p["oom_count"] == 1
    assert p["peak_vram_mib"] is None and p["successful_runs"] == 0  # not mixed with success
    res = env.submit(name="big", vram_mib=None, vram_auto=True)
    assert res["estimated_peak_vram_mib"] == int(18 * GIB * 1.25)
    # a success lower than oom_peak*1.25 does not lower the estimate
    b = res["job_id"]
    idx = env.job(b).assigned[0].index
    env.set_usage(b, 20 * GIB, index=idx)
    env.tick(2)
    finish(env, b, 0)
    env.tick()
    again = env.submit(name="big", vram_mib=None, vram_auto=True)
    assert again["estimated_peak_vram_mib"] == int(18 * GIB * 1.25)


# ----------------------------------------------------------------------------- dependencies


def test_dependency_blocked_then_pending_then_runs(config, tmp_path):
    env = make_env(config, tmp_path, DependencyEngine())
    a = env.submit(name="a")["job_id"]
    b = env.submit(name="b", after_ok=[a])
    assert b["state"] == "BLOCKED" and b["started"] is False
    assert "waiting for" in b["queued_reason"] and str(a) in b["queued_reason"]
    env.tick()
    assert env.state(b["job_id"]) == "BLOCKED"
    finish(env, a, 0)
    env.tick()  # a completes; engine promotes b; b placed in the same tick
    assert env.state(a) == "COMPLETED"
    assert env.state(b["job_id"]) == "STARTING"


def test_dependency_failed(config, tmp_path):
    env = make_env(config, tmp_path, DependencyEngine())
    a = env.submit(name="a")["job_id"]
    b = env.submit(after_ok=[a])["job_id"]
    finish(env, a, 2, ["bad"])
    env.tick()
    assert env.state(a) == "FAILED"
    assert env.state(b) == "DEPENDENCY_FAILED"
    assert env.job(b).finished_at is not None
    assert env.job(b).failure_reason == "dependency failed"


def test_dependency_already_completed_is_pending(config, tmp_path):
    env = make_env(config, tmp_path, DependencyEngine())
    a = env.submit(name="a")["job_id"]
    finish(env, a, 0)
    env.tick()
    b = env.submit(after_ok=[a])
    assert b["state"] in ("PENDING", "STARTING")


def test_dependency_hosts_passed_to_engine(config, tmp_path):
    env = make_env(config, tmp_path, DependencyEngine())
    a = env.submit(name="a")["job_id"]
    env.submit(after_ok=[a])
    env.tick()
    inp = env.engine.inputs[-1]
    assert inp.dependency_hosts == {a: "local"} and inp.dependency_states[a] == JobState.STARTING
    assert inp.project_hosts["proj"] == frozenset({"local"})


# ----------------------------------------------------------------------------- violations


def test_violation_on_foreign_gpu_is_recorded_not_killed(env):
    from fakes import make_snapshot

    from gpuq.contracts.models import ProcInfo

    a = env.submit()["job_id"]
    pid = env.ex_local.runs[a].pids[0]

    def foreign():
        return [(5, ProcInfo(pid, 100)), (6, ProcInfo(424242, 100))]

    env.local.foreign_processes = foreign  # type: ignore[attr-defined]
    env.tick()
    env.tick()
    evs = [e for e in env.db.events(a) if e["type"] == "gpu_violation"]
    assert len(evs) == 1 and "local:5" in evs[0]["message"]
    assert env.ex_local.runs[a].status.state == "running"  # never killed
    assert env.state(a) in ("STARTING", "RUNNING")
    _ = make_snapshot


def test_violation_on_unassigned_managed_gpu(env):
    from fakes import make_snapshot

    from gpuq.contracts.models import ProcInfo

    a = env.submit()["job_id"]
    assigned = env.job(a).assigned[0].index
    other = 2 if assigned == 1 else 1
    pid = env.ex_local.runs[a].pids[0]
    env.local.snapshots = [
        make_snapshot("local", other, 183_359, 5000, processes=[ProcInfo(pid, 5000)]),
        make_snapshot("local", assigned, 183_359),
    ]
    env.tick()
    assert any(e["type"] == "gpu_violation" for e in env.db.events(a))
