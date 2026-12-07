"""E2E wiring (coordinator-owned): real engine + real local executor/shim, fake GPU backend.

Used via GPUQ_WIRING=e2e_wiring:build_components. GPU usage comes from GPUQ_E2E_USED_MIB
(per-GPU used MiB, comma separated for local:1,local:2) so tests can make jobs wait.
"""

from __future__ import annotations

import os

from fakes import FakeGpuBackend, make_snapshot

from gpuq.config import Config
from gpuq.core.components import Components
from gpuq.executor.local import LocalExecutor
from gpuq.scheduler.engine import CpSatEngine
from gpuq.wiring import RetryAwareExecutor


def build_components(config: Config) -> Components:
    used = [int(x) for x in os.environ.get("GPUQ_E2E_USED_MIB", "0,0").split(",")]
    snaps = [
        make_snapshot("local", i, 183_359, used_mib=u) for i, u in zip((1, 2), used, strict=False)
    ]
    executor = RetryAwareExecutor(
        LocalExecutor(config.path(config.storage.jobs_dir), 1 << 20, host="local")
    )
    return Components(
        engine=CpSatEngine(),
        backends={"local": FakeGpuBackend("local", snaps)},
        executors={"local": executor},
    )
