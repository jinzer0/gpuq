"""NvmlBackend against a mocked pynvml module (no real GPU calls)."""

from __future__ import annotations

import os
from types import SimpleNamespace

from gpuq.config import HostConfig, config_from_dict
from gpuq.monitor.nvml import NvmlBackend

MIB = 1024 * 1024


class NVMLError(Exception):
    pass


class FakeNvml:
    """Eight devices; index i has uuid 'GPU-i' unless overridden."""

    def __init__(self, count=8):
        self.count = count
        self.uuids = {i: f"GPU-{i}" for i in range(count)}
        self.mem = {i: (1000 * MIB, 200 * MIB) for i in range(count)}  # total, used
        self.procs: dict[int, list] = {i: [] for i in range(count)}
        self.fail_mem: set[int] = set()
        self.fail_init = False
        self.touched: list[int] = []
        self.inited = 0

    def nvmlInit(self):
        if self.fail_init:
            raise NVMLError("driver not loaded")
        self.inited += 1

    def nvmlShutdown(self):
        self.inited -= 1

    def nvmlDeviceGetCount(self):
        return self.count

    def nvmlDeviceGetHandleByIndex(self, i):
        if i >= self.count:
            raise NVMLError("invalid argument")
        self.touched.append(i)
        return i

    def nvmlDeviceGetUUID(self, h):
        return self.uuids[h].encode()  # bytes on old bindings

    def nvmlDeviceGetMemoryInfo(self, h):
        if h in self.fail_mem:
            raise NVMLError("GPU is lost")
        total, used = self.mem[h]
        return SimpleNamespace(total=total, used=used, free=total - used)

    def nvmlDeviceGetComputeRunningProcesses(self, h):
        return self.procs[h]


def _host(indices=(1, 2), uuids=None):
    uuids = uuids or {1: "GPU-1", 2: "GPU-2"}
    cfg = config_from_dict(
        {
            "hosts": {
                "local": {
                    "type": "local",
                    "gpus": [
                        {"physical_index": i, "model": "B200", "uuid": uuids[i]} for i in indices
                    ],
                }
            }
        }
    )
    return cfg.hosts["local"]


def _backend(nvml, host=None):
    return NvmlBackend(host or _host(), nvml=nvml, clock=lambda: 42.0)


def test_snapshot_only_allowlisted_gpus_and_values():
    nv = FakeNvml()
    nv.procs[1] = [
        SimpleNamespace(pid=os.getpid(), usedGpuMemory=50 * MIB),
        SimpleNamespace(pid=os.getpid(), usedGpuMemory=50 * MIB),  # duplicate pid listed twice
        SimpleNamespace(pid=1, usedGpuMemory=None),  # memory not available
    ]
    snaps = _backend(nv).snapshot()
    assert [str(s.ref) for s in snaps] == ["local:1", "local:2"]
    s = snaps[0]
    assert s.ok and s.error is None and s.model == "B200" and s.uuid == "GPU-1"
    assert (s.total_mib, s.used_mib, s.free_mib, s.ts) == (1000, 200, 800, 42.0)
    assert [(p.pid, p.used_mib) for p in s.processes] == [(os.getpid(), 50), (1, 0)]
    assert s.processes[0].start_time is not None  # via /proc
    assert all(p.job_id is None for p in s.processes)
    assert set(nv.touched) == {1, 2}  # GPUs 0, 3-7 are never opened by snapshot()


def test_uuid_mismatch_marks_gpu_not_ok_on_every_snapshot():
    nv = FakeNvml()
    b = _backend(nv)
    assert all(s.ok for s in b.snapshot())
    nv.uuids[2] = "GPU-other"  # indices re-ordered after a driver/hardware change
    snaps = {s.ref.index: s for s in b.snapshot()}
    assert snaps[1].ok and not snaps[2].ok
    assert "uuid mismatch" in snaps[2].error and snaps[2].total_mib == 0
    assert snaps[2].processes == ()
    nv.uuids[2] = "GPU-2"
    assert all(s.ok for s in b.snapshot())  # verified again each time


def test_local_gpus_without_uuid_are_used_by_index_unverified():
    host = config_from_dict(
        {"hosts": {"local": {"type": "local", "gpus": [{"physical_index": 1, "model": "B200"}]}}}
    ).hosts["local"]
    nv = FakeNvml()
    nv.uuids[1] = "GPU-anything"
    (s,) = _backend(nv, host).snapshot()
    assert s.ok and s.uuid == "GPU-anything"  # reported, not checked
    assert set(nv.touched) == {1}


def test_per_gpu_query_failure_is_not_ok_but_does_not_raise():
    nv = FakeNvml()
    nv.fail_mem.add(1)
    snaps = {s.ref.index: s for s in _backend(nv).snapshot()}
    assert not snaps[1].ok and "query failed" in snaps[1].error
    assert snaps[2].ok


def test_nvml_init_failure_returns_not_ok_snapshots_and_retries():
    nv = FakeNvml()
    nv.fail_init = True
    b = _backend(nv)
    snaps = b.snapshot()
    assert len(snaps) == 2 and not any(s.ok for s in snaps)
    assert "NVML init failed" in snaps[0].error
    nv.fail_init = False
    assert all(s.ok for s in b.snapshot())
    b.shutdown()
    assert nv.inited == 0


def test_foreign_processes_on_non_allowlisted_gpus_only():
    nv = FakeNvml()
    nv.procs[0] = [SimpleNamespace(pid=111, usedGpuMemory=10 * MIB)]
    nv.procs[1] = [SimpleNamespace(pid=222, usedGpuMemory=10 * MIB)]  # allowlisted: not foreign
    nv.procs[5] = [SimpleNamespace(pid=333, usedGpuMemory=20 * MIB)]
    out = _backend(nv).foreign_processes()
    assert [(i, p.pid, p.used_mib) for i, p in out] == [(0, 111, 10), (5, 333, 20)]


def test_foreign_scan_tolerates_failures():
    nv = FakeNvml()
    nv.procs[4] = [SimpleNamespace(pid=9, usedGpuMemory=MIB)]
    orig = nv.nvmlDeviceGetComputeRunningProcesses

    def flaky(h):
        if h == 3:
            raise NVMLError("boom")
        return orig(h)

    nv.nvmlDeviceGetComputeRunningProcesses = flaky
    assert [(i, p.pid) for i, p in _backend(nv).foreign_processes()] == [(4, 9)]
    nv2 = FakeNvml()
    nv2.fail_init = True
    assert _backend(nv2).foreign_processes() == []


def test_backend_satisfies_protocol_and_host_name():
    from gpuq.contracts.protocols import GpuBackend

    b = _backend(FakeNvml())
    assert isinstance(b, GpuBackend) and b.host == "local"
    assert isinstance(_host(), HostConfig)
