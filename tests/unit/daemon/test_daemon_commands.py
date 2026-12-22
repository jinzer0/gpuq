"""IPC command semantics through the handlers: validation, idempotency, cancel/retry/urgent,
show, wait, logs, explain, status, dry-run, listings."""

from __future__ import annotations

import threading
import time

import pytest
from daemon_harness import GIB

from gpuq.contracts.errors import ErrorCode, GpuqError

BIG = 150 * GIB


def finish(env, job_id, code=0, stderr=()):
    env.ex_local.finish(job_id, code, stderr)


# ----------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "over, code",
    [
        ({"command": []}, ErrorCode.MISSING_COMMAND),
        ({"command": [""]}, ErrorCode.MISSING_COMMAND),
        ({"gpus": 0}, ErrorCode.USAGE),
        ({"gpus": 3}, ErrorCode.TOO_MANY_GPUS),
        ({"host": "nope"}, ErrorCode.UNKNOWN_HOST),
        ({"host": "rtx5090"}, ErrorCode.HOST_NOT_ENABLED),
        ({"after_ok": [4242]}, ErrorCode.UNKNOWN_DEPENDENCY),
        ({"vram_mib": None}, ErrorCode.INVALID_VRAM),
        ({"vram_mib": -5}, ErrorCode.INVALID_VRAM),
        ({"vram_mib": 400 * GIB}, ErrorCode.VRAM_EXCEEDS_CAPACITY),
        ({"margin": -0.5}, ErrorCode.USAGE),
        ({"project": ""}, ErrorCode.USAGE),
    ],
)
def test_submit_validation_errors_have_hints(env, over, code):
    with pytest.raises(GpuqError) as e:
        env.submit(**over)
    assert e.value.code == code
    assert e.value.hint, f"{code} must carry a hint"
    assert env.db.max_job_id() == 0  # nothing persisted


def test_too_many_gpus_for_remote_pinned_host(env):
    with pytest.raises(GpuqError) as e:
        env.submit(project="remote-ok", host="rtx5090", gpus=2)
    assert e.value.code == ErrorCode.TOO_MANY_GPUS


def test_capacity_check_uses_each_hosts_buffer(env):
    # rtx5090: 32607 - 1024 = 31583 usable
    with pytest.raises(GpuqError) as e:
        env.submit(project="remote-ok", host="rtx5090", vram_mib=29_000)  # reserved 31900
    assert e.value.code == ErrorCode.VRAM_EXCEEDS_CAPACITY
    assert env.submit(project="remote-ok", host="rtx5090", vram_mib=25_000)["started"]


def test_standard_vllm_full_gpu_settings_fit(env):
    # documented vLLM settings: RTX 5090 --vram 30G, B200 --vram 172G, both with --margin 0
    r = env.submit(project="remote-ok", host="rtx5090", vram_mib=30 * 1024, margin=0.0)
    assert r["started"] and r["reserved_vram_mib"] == 30 * 1024
    r = env.submit(host="local", vram_mib=172 * 1024, margin=0.0)
    assert r["started"] and r["reserved_vram_mib"] == 172 * 1024


def test_margin_zero_and_custom_margin(env):
    r = env.submit(vram_mib=1000, margin=0)
    assert r["reserved_vram_mib"] == 1000
    r = env.submit(vram_mib=1000, margin=0.5)
    assert r["reserved_vram_mib"] == 1500


def test_unknown_command_is_protocol_error(env):
    with pytest.raises(GpuqError) as e:
        env.call("bogus")
    assert e.value.code == ErrorCode.PROTOCOL_ERROR and "submit" in e.value.hint


# ----------------------------------------------------------------------------- idempotency


def test_idempotency_duplicate_and_conflict(env):
    a = env.submit(idempotency_key="k1", name="x")
    assert a["duplicate"] is False
    b = env.submit(idempotency_key="k1", name="x", env={"CHANGED": "1"})  # env may drift
    assert b["duplicate"] is True and b["job_id"] == a["job_id"]
    assert env.db.max_job_id() == 1
    with pytest.raises(GpuqError) as e:
        env.submit(idempotency_key="k1", name="x", vram_mib=20 * GIB)
    assert e.value.code == ErrorCode.IDEMPOTENCY_CONFLICT and e.value.hint
    # keys are scoped per project
    c = env.submit(idempotency_key="k1", name="x", project="other")
    assert c["duplicate"] is False and c["job_id"] != a["job_id"]


def test_idempotency_duplicate_reports_current_state(env):
    a = env.submit(idempotency_key="k", name="x")["job_id"]
    finish(env, a, 0)
    env.tick()
    b = env.submit(idempotency_key="k", name="x")
    assert b["duplicate"] is True and b["state"] == "COMPLETED"


# ----------------------------------------------------------------------------- cancel


def test_cancel_pending_job_never_touches_executor(env):
    env.submit(vram_mib=BIG)
    env.submit(vram_mib=BIG)
    c = env.submit(vram_mib=BIG)["job_id"]
    res = env.call("cancel", job_id=c)
    assert res == {"cancelled": [c], "already_finished": []}
    j = env.job(c)
    assert j.state.value == "CANCELLED" and j.finished_at is not None
    assert c not in env.ex_local.runs and c not in env.ex_local.launch_calls


def test_cancel_running_job_releases_reservation_and_is_idempotent(env):
    a = env.submit()["job_id"]
    env.tick(40)
    res = env.call("cancel", job_id=a)
    assert res["cancelled"] == [a]
    assert env.state(a) == "CANCELLED" and env.reservations() == []
    assert env.ex_local.runs[a].status.signal == 15
    again = env.call("cancel", job_id=a)
    assert again == {"cancelled": [], "already_finished": [a]}
    env.tick()
    assert env.state(a) == "CANCELLED"


def test_cancel_frees_space_for_waiting_job(env):
    a = env.submit(vram_mib=BIG)["job_id"]
    env.submit(vram_mib=BIG)
    c = env.submit(vram_mib=BIG)["job_id"]
    env.call("cancel", job_id=a)
    env.tick()
    assert env.state(c) == "STARTING"


def test_cancel_unknown_job_and_missing_scope(env):
    with pytest.raises(GpuqError) as e:
        env.call("cancel", job_id=99)
    assert e.value.code == ErrorCode.JOB_NOT_FOUND
    with pytest.raises(GpuqError) as e:
        env.call("cancel")
    assert e.value.code == ErrorCode.USAGE and "--all" in e.value.hint
    with pytest.raises(GpuqError):
        env.call("cancel", project="proj")  # needs all=True


def test_cancel_all_for_project(env):
    ids = [env.submit(project="p1")["job_id"] for _ in range(2)]
    other = env.submit(project="p2")["job_id"]
    done = env.submit(project="p1")["job_id"]
    finish(env, done, 0)
    env.tick()
    res = env.call("cancel", project="p1", all=True)
    assert sorted(res["cancelled"]) == sorted(ids)
    assert env.state(other) in ("STARTING", "RUNNING")
    assert env.state(done) == "COMPLETED"


def test_cancel_requested_then_exit_with_signal_is_cancelled(env):
    a = env.submit()["job_id"]
    env.tick(40)
    # executor reports the cancel as not finished yet
    env.ex_local.cancel = lambda job_id, grace_s=10.0: False
    env.call("cancel", job_id=a)
    assert env.state(a) == "RUNNING"
    env.ex_local.finish(a, exit_code=None)
    env.tick()
    assert env.state(a) == "CANCELLED" and env.reservations() == []


# ----------------------------------------------------------------------------- retry / urgent


def test_retry_failed_job_with_new_vram(env):
    a = env.submit(vram_mib=10 * GIB)["job_id"]
    finish(env, a, 1, ["x"])
    env.tick()
    assert env.state(a) == "FAILED"
    res = env.call("retry", job_id=a, vram_mib=20 * GIB)
    assert res == {
        "job_id": a,
        "state": "STARTING",
        "reserved_vram_mib": env.job(a).reserved_mib_per_gpu,
    }
    j = env.job(a)
    assert j.spec.vram_mib == 20 * GIB and j.estimated_peak_mib == 20 * GIB
    assert j.reserved_mib_per_gpu == int(20 * GIB * 1.1) + (1 if 20 * GIB * 1.1 % 1 else 0)
    assert j.finished_at is None and j.exit_code is None
    assert env.ex_local.launch_calls.count(a) == 2  # relaunched; the daemon never calls cleanup


def test_retry_without_vram_keeps_reservation(env):
    a = env.submit(vram_mib=10 * GIB, retry={"oom_retry": False})["job_id"]
    finish(env, a, 1, ["CUDA out of memory"])
    env.tick()
    assert env.state(a) == "OOM"
    reserved = env.job(a).reserved_mib_per_gpu
    env.call("retry", job_id=a)
    assert env.job(a).reserved_mib_per_gpu == reserved


def test_retry_invalid_state_and_capacity(env):
    a = env.submit()["job_id"]
    with pytest.raises(GpuqError) as e:
        env.call("retry", job_id=a)
    assert e.value.code == ErrorCode.INVALID_STATE and e.value.hint
    finish(env, a, 1)
    env.tick()
    with pytest.raises(GpuqError) as e:
        env.call("retry", job_id=a, vram_mib=500 * GIB)
    assert e.value.code == ErrorCode.VRAM_EXCEEDS_CAPACITY
    finish_ok = env.submit()["job_id"]
    finish(env, finish_ok, 0)
    env.tick()
    with pytest.raises(GpuqError) as e:
        env.call("retry", job_id=finish_ok)
    assert e.value.code == ErrorCode.INVALID_STATE  # COMPLETED is not retryable


def test_retry_cancelled_and_blocked_by_dependency(env):
    a = env.submit(vram_mib=BIG)["job_id"]
    env.submit(vram_mib=BIG)
    c = env.submit(vram_mib=BIG)["job_id"]  # pending
    env.call("cancel", job_id=c)
    env.call("retry", job_id=c)
    assert env.state(c) == "PENDING"
    dep = env.submit(after_ok=[a])["job_id"]
    assert env.state(dep) == "BLOCKED"
    env.call("cancel", job_id=dep)
    env.call("retry", job_id=dep)
    assert env.state(dep) == "BLOCKED"  # dependency still unfinished


def test_urgent_flag_and_event(env):
    env.submit(vram_mib=BIG)
    env.submit(vram_mib=BIG)
    c = env.submit(vram_mib=BIG)["job_id"]
    res = env.call("urgent", job_id=c)
    assert res == {"job_id": c, "state": "PENDING", "urgent": True}
    assert env.job(c).urgent is True
    assert any(e["type"] == "urgent" for e in env.db.events(c))
    assert env.call("urgent", job_id=c)["urgent"] is True  # idempotent
    assert len([e for e in env.db.events(c) if e["type"] == "urgent"]) == 1
    assert "urgent" in env.call("show", job_id=c)["flags"]
    running = env.submit()["job_id"]
    with pytest.raises(GpuqError) as e:
        env.call("urgent", job_id=running)
    assert e.value.code == ErrorCode.INVALID_STATE
    # submit --urgent records the event too
    u = env.submit(urgent=True, vram_mib=BIG)["job_id"]
    assert env.job(u).urgent and any(e["type"] == "urgent" for e in env.db.events(u))


# ----------------------------------------------------------------------------- show


def test_show_masks_secret_env_and_has_core_fields(env):
    a = env.submit(
        name="exp",
        env={"HF_TOKEN": "hunter2", "WANDB_API_KEY": "k", "MY_SECRET": "s", "LR": "0.1"},
        git_head="abc123",
        git_dirty=True,
    )["job_id"]
    d = env.call("show", job_id=a)
    assert d["env"] == {"HF_TOKEN": "***", "WANDB_API_KEY": "***", "MY_SECRET": "***", "LR": "0.1"}
    assert d["git_head"] == "abc123" and d["git_dirty"] is True
    assert d["command_argv"] == ["python", "train.py"] and d["job_id"] == a
    assert d["state"] == "STARTING" and d["retry_policy"]["max_oom_retries"] == 1
    assert d["oom"] is None and d["stderr_tail"] == []
    assert "hunter2" not in repr(env.call("show", job_id=a, full=True))
    assert "hunter2" not in repr(env.call("jobs")) + repr(env.call("queue"))
    assert "hunter2" not in repr([dict(e) for e in env.db.events(a)])
    assert env.call("show", job_id=a, full=True)["events"][0]["type"] == "submitted"
    assert "events" not in env.call("show", job_id=a)


def test_show_unknown_job(env):
    with pytest.raises(GpuqError) as e:
        env.call("show", job_id=77)
    assert e.value.code == ErrorCode.JOB_NOT_FOUND and e.value.hint
    with pytest.raises(GpuqError):
        env.call("show", job_id="x")


def test_peak_vs_declared_suggestion(env):
    a = env.submit(vram_mib=40 * GIB)["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 10 * GIB, index=idx)
    env.tick(2)
    finish(env, a, 0)
    env.tick()
    d = env.call("show", job_id=a)["peak_vs_declared"]
    assert d["peak_mib"] == 10 * GIB and d["declared_mib"] == 40 * GIB
    assert d["ratio"] == pytest.approx(0.25)
    assert d["suggested_vram_mib"] == 12 * GIB  # 10G x 1.2 rounded up to whole GiB
    b = env.submit(vram_mib=12 * GIB)["job_id"]
    idx = env.job(b).assigned[0].index
    env.set_usage(b, 11 * GIB, index=idx)
    env.tick(2)
    finish(env, b, 0)
    env.tick()
    d = env.call("show", job_id=b)["peak_vs_declared"]
    assert d["suggested_vram_mib"] is None and d["ratio"] == pytest.approx(11 / 12)


# ----------------------------------------------------------------------------- wait


def test_wait_already_terminal_returns_immediately(env):
    a = env.submit()["job_id"]
    finish(env, a, 0)
    env.tick()
    t0 = time.monotonic()
    events, final = env.call("wait", job_ids=[a])
    assert time.monotonic() - t0 < 1.0
    assert events == [] and final["timed_out"] is False
    r = final["results"][0]
    assert r["state"] == "COMPLETED" and r["exit_code"] == 0
    assert r["summary"].startswith(f"job {a} COMPLETED in ")


def test_wait_summary_has_peak_vs_declared(env):
    a = env.submit(vram_mib=40 * GIB)["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 38 * GIB, index=idx)
    env.tick(2)
    env.clock.advance(3700)
    finish(env, a, 0)
    env.tick()
    _, final = env.call("wait", job_ids=[a])
    s = final["results"][0]["summary"]
    assert "COMPLETED in 1h" in s and "peak 38.0G / declared 40.0G (95%)" in s


def test_wait_streams_state_changes_all_mode(env):
    a = env.submit()["job_id"]
    b = env.submit()["job_id"]
    out: dict = {}

    def run():
        out["res"] = env.call("wait", job_ids=[a, b], timeout_s=20)

    polled = threading.Event()
    orig = env.db.get_jobs

    def spy(ids):
        r = orig(ids)
        polled.set()
        return r

    env.db.get_jobs = spy  # type: ignore[method-assign]
    t = threading.Thread(target=run)
    t.start()
    assert polled.wait(10)  # wait has seen the initial states (a loaded machine is slow)
    finish(env, a, 0)
    env.tick(40)
    time.sleep(0.3)
    assert t.is_alive()  # b not finished: "all" keeps waiting
    finish(env, b, 1, ["boom"])
    env.tick()
    t.join(10)
    events, final = out["res"]
    assert final["timed_out"] is False
    assert [r["state"] for r in final["results"]] == ["COMPLETED", "FAILED"]
    assert {"job_id": a, "state": "STARTING"} in events
    assert any(e["job_id"] == a and e["state"] == "COMPLETED" for e in events)


def test_wait_any_returns_on_first_finished(env):
    a = env.submit()["job_id"]
    b = env.submit()["job_id"]
    out: dict = {}
    t = threading.Thread(target=lambda: out.update(res=env.call("wait", job_ids=[a, b], any=True)))
    t.start()
    time.sleep(0.2)
    finish(env, b, 0)
    env.tick()
    t.join(10)
    _, final = out["res"]
    assert [r["job_id"] for r in final["results"]] == [b]
    assert final["timed_out"] is False


def test_wait_timeout(env):
    a = env.submit()["job_id"]
    t0 = time.monotonic()
    _, final = env.call("wait", job_ids=[a], timeout_s=0.4)
    assert 0.3 < time.monotonic() - t0 < 3
    assert final["timed_out"] is True
    assert final["results"][0]["state"] == "STARTING"
    assert "not finished" in final["results"][0]["summary"]


def test_wait_validation(env):
    with pytest.raises(GpuqError) as e:
        env.call("wait", job_ids=[])
    assert e.value.code == ErrorCode.USAGE and e.value.hint
    with pytest.raises(GpuqError) as e:
        env.call("wait", job_ids=[999])
    assert e.value.code == ErrorCode.JOB_NOT_FOUND


def test_wait_does_not_see_oom_when_auto_retried(env):
    a = env.submit(vram_mib=10 * GIB)["job_id"]
    finish(env, a, 1, ["CUDA out of memory"])
    env.tick()
    seen = []
    orig = env.db.get_jobs

    def spy(ids):
        r = orig(ids)
        seen.extend(j.state.value for j in r.values())
        return r

    env.db.get_jobs = spy  # type: ignore[method-assign]
    _, final = env.call("wait", job_ids=[a], timeout_s=0.3)
    assert final["timed_out"] is True and "OOM" not in seen  # PENDING/STARTING retry in flight


def test_wait_summary_for_oom_failed_cancelled_dependency(env):
    a = env.submit(vram_mib=10 * GIB, retry={"oom_retry": False})["job_id"]
    finish(env, a, 1, ["CUDA out of memory"])
    env.tick()
    b = env.submit()["job_id"]
    finish(env, b, 2, ["x"])
    env.tick()
    c = env.submit()["job_id"]
    env.call("cancel", job_id=c)
    _, f = env.call("wait", job_ids=[a, b, c])
    s = [r["summary"] for r in f["results"]]
    assert "OOM" in s[0] and f"gpuq retry {a} --vram" in s[0]
    assert "FAILED" in s[1] and "exit code 2" in s[1]
    assert "CANCELLED" in s[2]


# ----------------------------------------------------------------------------- logs


def test_logs_via_executor_and_not_started(env):
    a = env.submit()["job_id"]
    env.ex_local.runs[a].stdout.extend(["l1", "l2", "l3"])
    d = env.call("logs", job_id=a, tail=2)
    assert d["lines"] == ["l2", "l3"] and d["truncated_lines"] == 1 and d["stream"] == "stdout"
    env.ex_local.runs[a].stderr.append("warn: x")
    assert env.call("logs", job_id=a, stream="stderr")["lines"] == ["warn: x"]
    assert env.call("logs", job_id=a, grep="l1")["lines"] == ["l1"]
    env.submit(vram_mib=BIG)
    env.submit(vram_mib=BIG)
    p = env.submit(vram_mib=BIG)["job_id"]
    d = env.call("logs", job_id=p)
    assert d["lines"] == [] and "not started" in d["note"]
    with pytest.raises(GpuqError) as e:
        env.call("logs", job_id=a, stream="weird")
    assert e.value.code == ErrorCode.USAGE


def test_logs_follow_streams_until_terminal(env):
    a = env.submit()["job_id"]
    run = env.ex_local.runs[a]
    run.stdout.extend(["one", "two"])
    out: dict = {}
    t = threading.Thread(target=lambda: out.update(res=env.call("logs", job_id=a, follow=True)))
    t.start()
    time.sleep(0.4)
    run.stdout.append("three")
    time.sleep(1.3)
    run.stdout.append("four")
    time.sleep(1.3)
    finish(env, a, 0)
    env.tick()
    t.join(10)
    events, final = out["res"]
    streamed = [ln for e in events for ln in e["lines"]]
    assert streamed == ["one", "two", "three", "four"]
    assert events[0]["lines"] == ["one", "two"]
    assert final["job_id"] == a and final["lines"] == []


def test_new_lines_overlap_logic():
    from gpuq.core.handlers import Handlers

    f = Handlers._new_lines
    assert f([], ["a", "b"]) == ["a", "b"]
    assert f(["a", "b"], ["a", "b"]) == []
    assert f(["a", "b"], ["b", "c", "d"]) == ["c", "d"]
    assert f(["x"], ["p", "q"]) == ["p", "q"]  # no overlap: emit everything


# ----------------------------------------------------------------------------- explain / dry-run


def test_explain_pending_with_gpu_rows_and_remote_reason(env):
    env.submit(vram_mib=BIG)
    env.submit(vram_mib=BIG)
    c = env.submit(vram_mib=BIG)["job_id"]
    env.tick()
    d = env.call("explain", job_id=c)
    assert d["state"] == "PENDING" and "needs 165.0G reserved on 1 GPU" in d["summary"]
    rows = {g["gpu"]: g for g in d["gpus"]}
    assert rows["local:1"]["short_by_mib"] > 0 and rows["local:1"]["needed_mib"] == int(
        150 * GIB * 1.1
    )
    assert "not enabled for project" in rows["rtx5090:0"]["reason"]
    assert any("start automatically" in n for n in d["notes"])
    assert d["waiting_s"] is not None


def test_explain_blocked_running_and_unknown(env):
    a = env.submit()["job_id"]
    b = env.submit(after_ok=[a])["job_id"]
    d = env.call("explain", job_id=b)
    assert d["state"] == "BLOCKED" and f"job {a}" in d["summary"]
    d = env.call("explain", job_id=a)
    assert d["state"] == "STARTING" and d["gpus"] == []
    with pytest.raises(GpuqError):
        env.call("explain", job_id=999)


def test_dry_run_does_not_persist(env):
    r = env.submit(dry_run=True, vram_mib=40 * GIB)
    assert r["dry_run"] is True and r["job_id"] is None and r["started"] is True
    assert sorted(r["candidate_gpus"]) == ["local:1", "local:2"] and r["queued_reason"] is None
    assert env.db.max_job_id() == 0 and env.ex_local.launch_calls == []
    env.submit(vram_mib=BIG)
    env.submit(vram_mib=BIG)
    r = env.submit(dry_run=True, vram_mib=BIG)
    assert r["started"] is False and r["candidate_gpus"] == []
    assert r["queued_reason"].startswith("queued:")
    assert env.db.max_job_id() == 2


def test_dry_run_validates_like_submit(env):
    with pytest.raises(GpuqError) as e:
        env.submit(dry_run=True, host="rtx5090")
    assert e.value.code == ErrorCode.HOST_NOT_ENABLED


def test_submit_while_recovering_queues_with_reason(config, tmp_path):
    from daemon_harness import make_env

    e = make_env(config, tmp_path, first_tick=False)
    r = e.submit()
    assert r["state"] == "PENDING" and "recovering" in r["queued_reason"]
    e.tick()
    assert e.state(r["job_id"]) == "STARTING"


# ----------------------------------------------------------------------------- listings / status


def test_queue_jobs_history(env):
    a = env.submit(project="p1", name="a")["job_id"]
    env.submit(vram_mib=BIG, project="p2")
    env.submit(vram_mib=BIG, project="p2")
    c = env.submit(vram_mib=BIG, project="p1")["job_id"]
    q = env.call("queue")
    assert [j["job_id"] for j in q["jobs"]] == [c] and q["jobs"][0]["state"] == "PENDING"
    assert env.call("queue", project="p2")["total"] == 0
    assert env.call("jobs", project="p1")["total"] == 2
    assert len(env.call("jobs", limit=1)["jobs"]) == 1 and env.call("jobs", limit=1)["total"] == 4
    assert env.call("jobs", states=["pending"])["jobs"][0]["job_id"] == c
    with pytest.raises(GpuqError) as e:
        env.call("jobs", states=["nope"])
    assert e.value.code == ErrorCode.USAGE
    finish(env, a, 0)
    env.tick()
    h = env.call("history")
    assert [j["job_id"] for j in h["jobs"]] == [a]
    assert env.call("history", since_s=1)["total"] == 1
    env.clock.advance(100)
    assert env.call("history", since_s=1)["total"] == 0
    j = h["jobs"][0]
    assert j["project"] == "p1" and j["name"] == "a" and j["exit_code"] == 0
    assert j["command"] == "python train.py" and j["submitted_at"].endswith("Z")


def test_status_data_splits_managed_and_external(env):
    from fakes import make_snapshot

    from gpuq.contracts.models import ProcInfo

    a = env.submit(vram_mib=40 * GIB)["job_id"]
    idx = env.job(a).assigned[0].index
    pid = env.ex_local.runs[a].pids[0]
    ext = ProcInfo(777, 5 * GIB)
    env.local.snapshots = [
        make_snapshot("local", idx, 183_359, 25 * GIB, processes=[ProcInfo(pid, 20 * GIB), ext]),
        make_snapshot("local", 2 if idx == 1 else 1, 183_359),
    ]
    env.tick(2)
    st = env.call("status")
    g = {x["gpu"]: x for x in st["gpus"]}[f"local:{idx}"]
    assert g["managed_used_mib"] == 20 * GIB and g["external_used_mib"] == 5 * GIB
    assert g["reserved_mib"] == int(40 * GIB * 1.1)
    assert g["pending_reservation_mib"] == int(40 * GIB * 1.1) - 20 * GIB
    assert g["effective_free_mib"] == 183_359 - 25 * GIB - g["pending_reservation_mib"] - 2048
    assert g["job_ids"] == [a] and g["ok"] is True and g["stagger_until_job"] == a
    assert st["project_counts"]["proj"] == {"running": 1, "pending": 0, "blocked": 0}
    assert st["daemon"]["recovering"] is False and st["totals"]["gpus_total"] == 3
    assert len(st["gpus"]) == 3 and st["drains"] == []
    only = env.call("status", project="nobody")
    assert only["project_counts"] == {"nobody": {"running": 0, "pending": 0, "blocked": 0}}


def test_status_shows_unreachable_host_gpu_not_ok(env):
    env.remote.unreachable = True
    env.tick()
    g = {x["gpu"]: x for x in env.call("status")["gpus"]}["rtx5090:0"]
    assert g["ok"] is False and g["effective_free_mib"] == 0 and g["error"]


def test_status_reports_drains_from_engine(env):
    from dataclasses import replace

    from gpuq.contracts.models import Drain, GpuRef

    c = env.submit(vram_mib=BIG)["job_id"]
    env.submit(vram_mib=BIG)
    d = env.submit(vram_mib=BIG)["job_id"]
    orig = env.engine.plan

    def plan(inp):
        out = orig(inp)
        return replace(out, drains=(Drain(d, (GpuRef("local", 1),), "starvation", inp.now),))

    env.engine.plan = plan
    env.tick()
    st = env.call("status")
    assert st["drains"][0]["job_id"] == d and st["drains"][0]["gpus"] == ["local:1"]
    assert {g["gpu"]: g for g in st["gpus"]}["local:1"]["drained_for"] == d
    assert any(e["type"] == "drain_start" for e in env.db.events(d))
    assert "draining local:1" in " ".join(env.call("explain", job_id=d)["notes"])
    assert c


def test_status_watch_streams_until_cancelled(env):
    from gpuq.core.handlers import Ctx

    ctx = Ctx()
    gen = env.handlers.dispatch("status", {"watch": True, "interval_s": 0.2}, ctx)
    first = next(gen)
    second = next(gen)
    assert first["status"]["daemon"]["pid"] == second["status"]["daemon"]["pid"]
    ctx.cancelled.set()
    with pytest.raises(StopIteration):
        next(gen)


def test_doctor_checks(env):
    from dataclasses import replace

    uuids = {
        1: "GPU-00000000-0000-4000-8000-000000000001",
        2: "GPU-00000000-0000-4000-8000-000000000002",
    }
    env.local.snapshots = [replace(s, uuid=uuids[s.ref.index]) for s in env.local.snapshots]
    env.tick()
    d = env.call("doctor")
    names = {c["name"]: c for c in d["checks"]}
    assert names["database"]["level"] == "ok" and names["daemon"]["level"] == "ok"
    assert names["host:local"]["level"] == "ok" and names["gpu:local:1"]["level"] == "ok"
    env.remote.unreachable = True
    env.tick()
    names = {c["name"]: c for c in env.call("doctor")["checks"]}
    assert names["host:rtx5090"]["level"] == "error" and names["host:rtx5090"]["hint"]
    from fakes import make_snapshot

    env.local.snapshots = [make_snapshot("local", 1, ok=False), make_snapshot("local", 2)]
    env.local.snapshots[0] = type(env.local.snapshots[0])(
        **{**env.local.snapshots[0].__dict__, "error": "uuid mismatch: x"}
    )
    env.tick()
    names = {c["name"]: c for c in env.call("doctor")["checks"]}
    assert names["gpu:local:1"]["level"] == "error" and "UUID" in names["gpu:local:1"]["hint"]


def test_daemon_status_and_stop(env):
    s = env.call("daemon_status")
    assert s["pid"] > 0 and s["recovering"] is False and s["schema_version"] == 1
    from gpuq.core.handlers import Ctx

    ctx = Ctx()
    assert env.handlers.dispatch("daemon_stop", {}, ctx) == {"stopping": True}
    assert env.stops == []  # only after the response was flushed
    for fn in ctx.after_response:
        fn()
    assert env.stops == [1]
