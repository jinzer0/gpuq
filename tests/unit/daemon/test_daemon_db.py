"""Database: schema/migrations, permissions, atomic reservation, cleanup, metrics, profiles."""

from __future__ import annotations

import os
import sqlite3
import stat

import pytest
from daemon_harness import GIB, make_env

from gpuq import cleanup
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import GpuRef, JobSpec, JobState
from gpuq.database import MIGRATIONS, Database


def _spec(**kw):
    base = dict(command=("python", "x.py"), cwd="/tmp", env={"HF_TOKEN": "secret"}, project="p")
    base.update(kw)
    return JobSpec(**base)


def _insert(db, **kw):
    return db.insert_job(
        _spec(**kw),
        state=JobState.PENDING,
        estimated_peak_mib=1000,
        margin=0.1,
        reserved_mib=1100,
        now=100.0,
    )


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "x" / "jobs.db")
    yield d
    d.close()


def test_schema_tables_and_version(db):
    tables = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {
        "jobs",
        "gpu_reservations",
        "vram_profiles",
        "job_processes",
        "job_dependencies",
        "job_events",
        "gpu_metrics",
    } <= tables
    assert db.schema_version == len(MIGRATIONS)
    assert db.query_one("PRAGMA journal_mode")[0] == "wal"
    cols = {r["name"] for r in db.query("PRAGMA table_info(vram_profiles)")}
    assert "oom_peak_vram_mib" in cols
    jcols = {r["name"] for r in db.query("PRAGMA table_info(jobs)")}
    assert {
        "idempotency_key",
        "profile_key",
        "git_head",
        "git_dirty",
        "env",
        "retry_policy",
        "retry_count",
        "urgent",
        "state_uncertain",
        "boot_id",
        "observed_peak_vram_mib",
    } <= jcols


def test_db_file_is_private_and_reopen_keeps_data(tmp_path):
    p = tmp_path / "d" / "jobs.db"
    d = Database(p)
    jid = _insert(d)
    d.insert_metrics([(1.0, "local", 1, 1, 10, 5, 3, 4, 1, 2)])
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(p.parent).st_mode) == 0o700
    d.close()
    d2 = Database(p)  # migrations are idempotent
    assert d2.get_job(jid).spec.env == {"HF_TOKEN": "secret"}  # raw env kept for launching
    for suffix in ("-wal", "-shm"):
        f = str(p) + suffix
        if os.path.exists(f):
            assert stat.S_IMODE(os.stat(f).st_mode) == 0o600
    d2.close()


def test_newer_schema_is_refused(tmp_path):
    p = tmp_path / "n.db"
    c = sqlite3.connect(p)
    c.execute(f"PRAGMA user_version = {len(MIGRATIONS) + 5}")
    c.close()
    with pytest.raises(GpuqError) as e:
        Database(p)
    assert e.value.code == ErrorCode.CONFIG_ERROR


def test_job_roundtrip_and_unique_ids(db):
    ids = [_insert(db, name=f"n{i}") for i in range(5)]
    assert ids == sorted(set(ids))
    j = db.get_job(ids[0])
    assert j.spec.command == ("python", "x.py") and j.state == JobState.PENDING
    assert j.reserved_mib_per_gpu == 1100 and j.spec.retry.max_oom_retries == 1


def test_transition_validates_and_records_events(db):
    jid = _insert(db)
    with pytest.raises(GpuqError) as e:
        db.transition(jid, JobState.COMPLETED, 1.0)
    assert e.value.code == ErrorCode.INVALID_STATE
    db.transition(jid, JobState.CANCELLED, 2.0, message="bye", finished_at=2.0)
    ev = db.events(jid)
    assert [x["type"] for x in ev] == ["submitted", "state"]
    assert ev[-1]["from_state"] == "PENDING" and ev[-1]["to_state"] == "CANCELLED"
    with pytest.raises(GpuqError) as e:
        db.transition(999, JobState.CANCELLED, 1.0)
    assert e.value.code == ErrorCode.JOB_NOT_FOUND


def test_update_fields_rejects_unknown_columns(db):
    jid = _insert(db)
    with pytest.raises(ValueError):
        db.update_fields(jid, state="COMPLETED")


def test_reserve_is_atomic_for_multi_gpu(db, monkeypatch):
    jid = _insert(db, gpus=2)
    gpus = [GpuRef("local", 1), GpuRef("local", 2)]
    calls = []
    orig = db._insert_reservation

    def flaky(job_id, attempt, gpu, reserved, now):
        calls.append(gpu)
        if len(calls) == 2:
            raise sqlite3.OperationalError("disk I/O error (simulated)")
        orig(job_id, attempt, gpu, reserved, now)

    monkeypatch.setattr(db, "_insert_reservation", flaky)
    with pytest.raises(sqlite3.OperationalError):
        db.reserve(jid, gpus, 1100, 5.0)
    assert len(calls) == 2
    # nothing persisted: still PENDING, no reservation rows, no event, attempt unchanged
    assert db.get_job(jid).state == JobState.PENDING
    assert db.query("SELECT * FROM gpu_reservations") == []
    assert [e["type"] for e in db.events(jid)] == ["submitted"]
    assert db.get_extra(jid)["attempt"] == 0
    monkeypatch.setattr(db, "_insert_reservation", orig)
    job = db.reserve(jid, gpus, 1100, 6.0)
    assert job.state == JobState.RESERVED and job.assigned == tuple(gpus)
    assert len(db.active_reservations()) == 2


def test_reserve_requires_pending_and_distinct_gpus(db):
    jid = _insert(db)
    with pytest.raises(ValueError):
        db.reserve(jid, [GpuRef("local", 1), GpuRef("local", 1)], 10, 1.0)
    db.reserve(jid, [GpuRef("local", 1)], 10, 1.0)
    with pytest.raises(GpuqError):
        db.reserve(jid, [GpuRef("local", 2)], 10, 2.0)  # already RESERVED
    assert [r.gpu for r in db.active_reservations()] == [GpuRef("local", 1)]


def test_no_double_active_reservation_row(db):
    jid = _insert(db)
    db.reserve(jid, [GpuRef("local", 1)], 10, 1.0)
    with pytest.raises(sqlite3.IntegrityError), db.transaction():
        db._insert_reservation(jid, 1, GpuRef("local", 1), 10, 2.0)


def test_release_and_reserve_again_keeps_assignment_history(db):
    jid = _insert(db)
    db.reserve(jid, [GpuRef("local", 1)], 10, 1.0)
    db.release_reservations(jid, 2.0, "x")
    db.transition(jid, JobState.PENDING, 2.0)
    assert db.active_reservations() == []
    assert db.get_job(jid).assigned == (GpuRef("local", 1),)  # last attempt still visible
    db.reserve(jid, [GpuRef("local", 2)], 12, 3.0)
    assert db.get_job(jid).assigned == (GpuRef("local", 2),)


def test_idempotency_key_unique_per_project(db):
    _insert(db, idempotency_key="k")
    with pytest.raises(sqlite3.IntegrityError):
        _insert(db, idempotency_key="k")
    _insert(db, idempotency_key="k", project="other")


def test_transaction_rolls_back_and_nests(db):
    with pytest.raises(RuntimeError), db.transaction():
        _insert(db)
        with db.transaction():
            _insert(db)
        raise RuntimeError
    assert db.max_job_id() >= 0 and db.list_jobs() == []


def test_profile_storage(db):
    db.put_profile("p", "k", "B200", 1, peak_vram_mib=5, successful_runs=1, updated_at=1.0)
    db.put_profile("p", "k", "B200", 1, oom_peak_vram_mib=9, oom_count=1)
    p = db.get_profile("p", "k", "B200", 1)
    assert p["peak_vram_mib"] == 5 and p["oom_peak_vram_mib"] == 9
    assert db.find_profiles("p", "k", ["B200", "RTX5090"], 1) == [p]
    assert db.find_profiles("p", "k", ["B200"], 2) == []
    with pytest.raises(ValueError):
        db.put_profile("p", "k", "B200", 1, bogus=1)


# ----------------------------------------------------------------------------- cleanup / metrics


def _finished(env, name="j"):
    a = env.submit(name=name)["job_id"]
    env.ex_local.finish(a, 0)
    env.tick()
    return a


def test_cleanup_deletes_old_jobs_but_keeps_profiles(env):
    a = _finished(env, "old")
    idx_job = env.job(a)
    assert idx_job.state == JobState.COMPLETED
    env.db.put_profile(
        "proj", "old", "B200", 1, peak_vram_mib=5 * GIB, successful_runs=1, updated_at=1.0
    )
    env.clock.advance(10 * 86400)
    b = _finished(env, "recent")
    env.clock.advance(25 * 86400)  # a: 35 days old (> 30), b: 25 days
    assert cleanup.run(env.mgr) == 1
    assert env.db.get_job(a) is None and env.db.get_job(b) is not None
    assert env.db.events(a) == [] and a not in env.ex_local.runs  # executor.cleanup called
    assert env.db.query("SELECT * FROM gpu_reservations WHERE job_id=?", (a,)) == []
    assert env.db.get_profile("proj", "old", "B200", 1) is not None  # never deleted
    assert env.call("profiles")["profiles"]


def test_cleanup_skips_running_and_depended_on_jobs(env):
    a = _finished(env, "dep")
    env.clock.advance(40 * 86400)
    run = env.submit(name="live", after_ok=[a])["job_id"]  # alive job depends on a
    assert env.state(run) in ("PENDING", "BLOCKED", "STARTING")
    assert cleanup.run(env.mgr) == 0
    assert env.db.get_job(a) is not None


def test_cleanup_keeps_rows_when_executor_cleanup_fails(env):
    a = _finished(env)
    env.clock.advance(40 * 86400)

    def boom(job_id):
        raise OSError("ssh down")

    env.ex_local.cleanup = boom
    assert cleanup.run(env.mgr) == 0
    assert env.db.get_job(a) is not None


def test_cleanup_sweeps_remote_hosts_by_age(env):
    calls = []
    env.ex_remote.cleanup_older_than = lambda days: calls.append(days) or [7]
    cleanup.run(env.mgr)
    assert calls == [env.config.storage.job_retention_days]
    # an unreachable host is skipped; a failing sweep never breaks cleanup
    env.mgr.host_errors["rtx5090"] = "ssh down"
    cleanup.run(env.mgr)
    assert len(calls) == 1
    del env.mgr.host_errors["rtx5090"]

    def boom(days):
        raise OSError("ssh down")

    env.ex_remote.cleanup_older_than = boom
    assert cleanup.run(env.mgr) == 0


def test_cleanup_runs_at_most_daily(env):
    _finished(env)
    env.clock.advance(40 * 86400)
    assert cleanup.maybe_run(env.mgr) == 1
    env.clock.advance(3600)
    assert cleanup.maybe_run(env.mgr) is None
    env.clock.advance(86400)
    assert cleanup.maybe_run(env.mgr) == 0


def test_metrics_recorded_at_interval_and_pruned(env):
    env.db.execute("DELETE FROM gpu_metrics")
    env.mgr.metrics._last_record = None
    env.tick(1)
    rows = env.db.query("SELECT * FROM gpu_metrics")
    assert len(rows) == 3  # one per managed GPU
    env.tick(1)  # < metrics_interval_s (10): nothing new
    assert len(env.db.query("SELECT * FROM gpu_metrics")) == 3
    env.tick(10)
    assert len(env.db.query("SELECT * FROM gpu_metrics")) == 6
    env.clock.advance(31 * 86400)
    env.tick()
    ts = [r["ts"] for r in env.db.query("SELECT ts FROM gpu_metrics")]
    assert min(ts) > env.clock() - 30 * 86400


def test_metrics_separate_actual_and_reserved(env):
    a = env.submit(vram_mib=40 * GIB)["job_id"]
    idx = env.job(a).assigned[0].index
    env.set_usage(a, 10 * GIB, index=idx)
    env.mgr.metrics._last_record = None
    env.tick(2)
    r = env.db.query_one("SELECT * FROM gpu_metrics WHERE gpu_index=? ORDER BY ts DESC", (idx,))
    assert r["used_mib"] == 10 * GIB and r["managed_used_mib"] == 10 * GIB
    assert r["reserved_mib"] == int(40 * GIB * 1.1)


def test_oom_detection_helpers():
    from gpuq.recovery.oom import find_oom_lines, is_oom, oom_excerpt

    pats = ("OutOfMemoryError", "CUDA out of memory", r"CUBLAS_STATUS_ALLOC_FAILED")
    lines = ["ok", "torch.OutOfMemoryError: x", "CUBLAS_STATUS_ALLOC_FAILED when calling", "end"]
    assert find_oom_lines(lines, pats) == lines[1:3]
    assert is_oom(lines, pats) and not is_oom(["fine"], pats)
    assert is_oom(["a(b"], ["a(b"])  # invalid regex falls back to substring
    assert len(oom_excerpt(["CUDA out of memory"] * 20, pats)) == 5
    assert oom_excerpt(["CUDA out of memory" + "x" * 1000], pats)[0].endswith("...")


def test_db_path_from_components(config, tmp_path):
    e = make_env(config, tmp_path, db_name="custom.db")
    assert (tmp_path / "custom.db").exists() and e.db.path.endswith("custom.db")
