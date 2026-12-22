"""Changing the GPU allowlist between daemon restarts (edit config, `gpuq daemon stop`)."""

from __future__ import annotations

import copy
from dataclasses import replace

from daemon_harness import GIB, TOTAL, restart
from fakes import TEST_HOSTS, make_snapshot

from gpuq.config import config_from_dict


def _config_with_local(env, indices):
    hosts = copy.deepcopy(TEST_HOSTS)
    hosts["local"]["gpus"] = [{"physical_index": i, "model": "B200"} for i in indices]
    data = {
        "hosts": hosts,
        "projects": {},
        "storage": {k: str(v) for k, v in env.config.storage.__dict__.items()},
    }
    return config_from_dict(data)


def test_added_gpu_is_used_after_restart(env):
    env.local.snapshots.append(make_snapshot("local", 3, TOTAL))  # GPU 3 exists, not listed
    big = [env.submit(vram_mib=150 * GIB)["job_id"] for _ in range(3)]
    env.tick(40)
    assert sorted(env.job(j).assigned[0].index for j in big if env.job(j).assigned) == [1, 2]
    e2 = restart(replace(env, config=_config_with_local(env, [1, 2, 3])))
    e2.tick(40)
    e2.tick(40)
    assert e2.job(big[2]).assigned[0].index == 3


def test_removed_gpu_keeps_its_running_job_tracked(env):
    a = env.submit(vram_mib=150 * GIB)["job_id"]
    b = env.submit(vram_mib=150 * GIB)["job_id"]
    env.tick(40)
    on2 = a if env.job(a).assigned[0].index == 2 else b
    e2 = restart(replace(env, config=_config_with_local(env, [1])))
    e2.tick(40)
    assert e2.state(on2) == "RUNNING" and len(e2.reservations(on2)) == 1
    e2.ex_local.finish(on2, 0)
    e2.tick(5)
    assert e2.state(on2) == "COMPLETED" and e2.reservations(on2) == []
    c = e2.submit(vram_mib=150 * GIB)["job_id"]
    e2.ex_local.finish(on2 ^ a ^ b, 0)
    e2.tick(40)
    e2.tick(40)
    assert e2.job(c).assigned[0].index == 1  # never placed on the removed GPU 2
