"""Changing the GPU allowlist while jobs run: hot reload (the daemon re-reads an edited
config file) and across restarts."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import replace

from daemon_harness import GIB, TOTAL, restart
from fakes import TEST_HOSTS, FakeEngine, FakeExecutor, FakeGpuBackend, make_snapshot

from gpuq import daemon as daemon_mod
from gpuq.config import config_from_dict, load_config
from gpuq.core.components import Components


def _hosts(indices):
    hosts = copy.deepcopy(TEST_HOSTS)
    hosts["local"]["gpus"] = [{"physical_index": i, "model": "B200"} for i in indices]
    return hosts


def _config_with_local(env, indices):
    storage = {k: str(v) for k, v in env.config.storage.__dict__.items()}
    return config_from_dict({"hosts": _hosts(indices), "projects": {}, "storage": storage})


def _components(env):
    return Components(
        engine=env.engine,
        backends={"local": env.local, "rtx5090": env.remote},
        executors={"local": env.ex_local, "rtx5090": env.ex_remote},
    )


def _three_big_jobs(env):
    env.local.snapshots.append(make_snapshot("local", 3, TOTAL))  # GPU 3 exists, not listed
    big = [env.submit(vram_mib=150 * GIB)["job_id"] for _ in range(3)]
    env.tick(40)
    assert sorted(env.job(j).assigned[0].index for j in big if env.job(j).assigned) == [1, 2]
    return big


# ------------------------------------------------------------------------ hot reload


def test_hot_reload_adds_gpu_without_touching_running_jobs(env):
    big = _three_big_jobs(env)
    launches = list(env.ex_local.launch_calls)
    env.mgr.apply_config(_config_with_local(env, [1, 2, 3]), _components(env))
    env.tick(40)
    env.tick(40)
    assert env.job(big[2]).assigned[0].index == 3
    assert env.ex_local.launch_calls == [*launches, big[2]]  # running jobs not relaunched
    assert env.state(big[0]) == env.state(big[1]) == "RUNNING"


def test_hot_reload_removing_gpu_keeps_its_job_and_places_nothing_new_there(env):
    a = env.submit(vram_mib=150 * GIB)["job_id"]
    b = env.submit(vram_mib=150 * GIB)["job_id"]
    env.tick(40)
    on1, on2 = (a, b) if env.job(a).assigned[0].index == 1 else (b, a)
    env.mgr.apply_config(_config_with_local(env, [1]), _components(env))
    env.tick(40)
    assert env.state(on2) == "RUNNING" and len(env.reservations(on2)) == 1
    env.ex_local.finish(on2, 0)
    env.tick(5)
    assert env.state(on2) == "COMPLETED" and env.reservations(on2) == []
    c = env.submit(vram_mib=150 * GIB)["job_id"]
    env.tick(40)
    assert env.state(c) == "PENDING"  # GPU 2 is free but no longer listed
    env.ex_local.finish(on1, 0)
    env.tick(40)
    env.tick(40)
    assert env.job(c).assigned[0].index == 1


def test_hot_reload_removing_a_host_keeps_tracking_its_jobs(env):
    r = env.submit(vram_mib=20 * GIB, host="rtx5090", project="remote-ok")["job_id"]
    env.tick(40)
    assert env.job(r).assigned[0].host == "rtx5090"
    hosts = _hosts([1, 2])
    del hosts["rtx5090"]
    storage = {k: str(v) for k, v in env.config.storage.__dict__.items()}
    cfg = config_from_dict({"hosts": hosts, "projects": {}, "storage": storage})
    comps = Components(
        engine=env.engine, backends={"local": env.local}, executors={"local": env.ex_local}
    )
    env.mgr.apply_config(cfg, comps)
    env.tick(40)
    env.ex_remote.finish(r, 0)
    env.tick(5)
    assert env.state(r) == "COMPLETED" and env.reservations(r) == []


def test_daemon_rereads_edited_config_file_and_survives_a_broken_one(config, tmp_path, monkeypatch):
    storage = {k: str(v) for k, v in config.storage.__dict__.items()}
    cfg_file = tmp_path / "config.yaml"

    def write(indices):
        doc = {"hosts": _hosts(indices), "projects": {}, "storage": storage}
        cfg_file.write_text(json.dumps(doc))  # JSON is valid YAML

    def comps(_cfg):
        snaps = [make_snapshot("local", i, TOTAL) for i in (1, 2, 3)]
        return Components(
            engine=FakeEngine(),
            backends={"local": FakeGpuBackend("local", snaps)},
            executors={"local": FakeExecutor("local")},
        )

    write([1, 2])
    monkeypatch.setattr(daemon_mod, "load_components", comps)
    monkeypatch.setattr(daemon_mod, "CONFIG_CHECK_S", 0.05)
    cfg = load_config(str(cfg_file))
    cfg = replace(cfg, scheduler=replace(cfg.scheduler, poll_interval_s=0.05))
    d = daemon_mod.Daemon(cfg, comps(cfg))
    thread = d.start_in_thread()
    try:
        refs = lambda: sorted(str(r) for r in d.manager.managed_refs() if r.host == "local")  # noqa: E731
        assert refs() == ["local:1", "local:2"]
        time.sleep(0.02)
        write([1, 2, 3])
        _until(lambda: refs() == ["local:1", "local:2", "local:3"])
        cfg_file.write_text("hosts: [unclosed")
        _until(lambda: d.manager.config_error is not None)
        assert refs() == ["local:1", "local:2", "local:3"]  # previous config kept
        write([1])
        _until(lambda: refs() == ["local:1"])
        assert d.manager.config_error is None
    finally:
        d.request_stop()
        thread.join(15)


def test_file_caught_mid_write_is_not_loaded(config, tmp_path, monkeypatch):
    """An editor truncates then writes: the empty file must not be applied (no GPUs)."""
    storage = {k: str(v) for k, v in config.storage.__dict__.items()}
    cfg_file = tmp_path / "config.yaml"
    full = json.dumps({"hosts": _hosts([1, 2]), "projects": {}, "storage": storage})
    cfg_file.write_text(full)
    comps = Components(
        engine=FakeEngine(),
        backends={"local": FakeGpuBackend("local", [make_snapshot("local", 1, TOTAL)])},
        executors={"local": FakeExecutor("local")},
    )
    monkeypatch.setattr(daemon_mod, "load_components", lambda _cfg: comps)
    monkeypatch.setattr(daemon_mod, "CONFIG_CHECK_S", 1e9)  # only forced checks below
    d = daemon_mod.Daemon(load_config(str(cfg_file)), comps)
    thread = d.start_in_thread()
    try:
        cfg_file.write_text("")  # truncated, not written yet
        assert d.maybe_reload_config(force=True) is False  # first sight: wait
        cfg_file.write_text(full.replace('"physical_index": 2', '"physical_index": 3'))
        assert d.maybe_reload_config(force=True) is False  # changed again: still wait
        assert d.maybe_reload_config(force=True) is True  # stable: applied
        assert sorted(r.index for r in d.manager.managed_refs() if r.host == "local") == [1, 3]
    finally:
        d.request_stop()
        thread.join(15)


def _until(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline
        time.sleep(0.02)


# ------------------------------------------------------------------------ restart


def test_added_gpu_is_used_after_restart(env):
    big = _three_big_jobs(env)
    e2 = restart(replace(env, config=_config_with_local(env, [1, 2, 3])))
    e2.tick(40)
    e2.tick(40)
    assert e2.job(big[2]).assigned[0].index == 3
