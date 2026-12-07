"""NVML ``GpuBackend`` for the local host (PLAN §2.2, §6.1).

* Only allowlisted GPUs (from ``HostConfig.gpus``) are reported or ever touched.
* The index -> UUID mapping from the config is verified on EVERY snapshot; a mismatch makes
  that GPU ``ok=False`` (error "uuid mismatch") so nothing is ever placed on it.
* Per-GPU query failures yield ``ok=False`` snapshots; the method does not raise for them.
* ``foreign_processes()`` lists processes on NON-allowlisted local GPUs for post-hoc
  violation detection. The daemon only records a warning; it never kills anything.

``pynvml`` is imported lazily; tests inject a fake module through ``nvml=``.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from gpuq.config import GpuConfig, HostConfig
from gpuq.contracts import jobdir
from gpuq.contracts.models import GpuRef, GpuSnapshot, ProcInfo

log = logging.getLogger("gpuq.nvml")

_MIB = 1024 * 1024


def _text(value: Any) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else str(value)


class NvmlBackend:
    def __init__(
        self,
        host: HostConfig,
        nvml: Any | None = None,
        clock: Any = time.time,
    ) -> None:
        self.host = host.name
        self.host_config = host
        self._gpus: tuple[GpuConfig, ...] = tuple(host.gpus)
        self._nvml = nvml
        self._clock = clock
        self._inited = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ lifecycle
    def _mod(self) -> Any:
        if self._nvml is None:
            import pynvml  # lazy: only needed on a machine with a driver

            self._nvml = pynvml
        return self._nvml

    def _ensure_init(self) -> str | None:
        """Initialise NVML; returns an error string on failure (retried next snapshot)."""
        if self._inited:
            return None
        try:
            self._mod().nvmlInit()
            self._inited = True
            return None
        except Exception as e:  # noqa: BLE001 - any NVML/import failure
            return f"NVML init failed: {e}"

    def shutdown(self) -> None:
        with self._lock:
            if self._inited:
                try:
                    self._mod().nvmlShutdown()
                except Exception:  # noqa: BLE001
                    pass
                self._inited = False

    # ------------------------------------------------------------------ snapshots
    def _failed(self, g: GpuConfig, error: str) -> GpuSnapshot:
        return GpuSnapshot(
            ref=GpuRef(self.host, g.physical_index),
            uuid=g.uuid,
            model=g.model,
            total_mib=0,
            used_mib=0,
            free_mib=0,
            processes=(),
            ok=False,
            ts=self._clock(),
            error=error,
        )

    def _processes(self, nvml: Any, handle: Any) -> tuple[ProcInfo, ...]:
        seen: dict[int, ProcInfo] = {}
        for p in nvml.nvmlDeviceGetComputeRunningProcesses(handle) or []:
            used = getattr(p, "usedGpuMemory", None)
            used_mib = int(used) // _MIB if isinstance(used, int) and used >= 0 else 0
            pid = int(p.pid)
            if pid in seen:
                continue
            seen[pid] = ProcInfo(
                pid=pid,
                used_mib=used_mib,
                start_time=jobdir.proc_start_time(pid),
            )
        return tuple(seen.values())

    def _one(self, nvml: Any, g: GpuConfig) -> GpuSnapshot:
        ref = GpuRef(self.host, g.physical_index)
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(g.physical_index)
            uuid = _text(nvml.nvmlDeviceGetUUID(handle))
            if g.uuid is not None and uuid != g.uuid:
                return self._failed(
                    g, f"uuid mismatch: config has {g.uuid} but index {g.physical_index} is {uuid}"
                )
            mem = nvml.nvmlDeviceGetMemoryInfo(handle)
            procs = self._processes(nvml, handle)
            return GpuSnapshot(
                ref=ref,
                uuid=uuid,
                model=g.model,
                total_mib=int(mem.total) // _MIB,
                used_mib=int(mem.used) // _MIB,
                free_mib=int(mem.free) // _MIB,
                processes=procs,
                ok=True,
                ts=self._clock(),
            )
        except Exception as e:  # noqa: BLE001 - NVMLError and friends
            log.warning("NVML query for %s failed: %s", ref, e)
            return self._failed(g, f"NVML query failed: {e}")

    def snapshot(self) -> list[GpuSnapshot]:
        with self._lock:
            err = self._ensure_init()
            if err is not None:
                return [self._failed(g, err) for g in self._gpus]
            nvml = self._mod()
            return [self._one(nvml, g) for g in self._gpus]

    # ------------------------------------------------------------------ foreign GPUs
    def foreign_processes(self) -> list[tuple[int, ProcInfo]]:
        """Compute processes on local GPUs that are NOT in the allowlist (read-only).
        Returns ``[(gpu_index, ProcInfo), ...]``; unreadable GPUs are skipped."""
        with self._lock:
            if self._ensure_init() is not None:
                return []
            nvml = self._mod()
            allowed = {g.physical_index for g in self._gpus}
            out: list[tuple[int, ProcInfo]] = []
            try:
                count = int(nvml.nvmlDeviceGetCount())
            except Exception as e:  # noqa: BLE001
                log.warning("NVML device count failed: %s", e)
                return []
            for idx in range(count):
                if idx in allowed:
                    continue
                try:
                    handle = nvml.nvmlDeviceGetHandleByIndex(idx)
                    for p in self._processes(nvml, handle):
                        out.append((idx, p))
                except Exception as e:  # noqa: BLE001
                    log.debug("foreign scan of GPU %d failed: %s", idx, e)
            return out
