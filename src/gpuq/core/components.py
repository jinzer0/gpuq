"""Injected collaborators of the daemon.

The real implementations (task A engine, task B/C executors and remote backend, the NVML
backend) are wired by the coordinator in ``gpuq.wiring.build_components(config)``. Tests build
this dataclass directly from the fakes (or point ``GPUQ_WIRING=module:function`` at a
function returning it).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gpuq.contracts.protocols import Engine, Executor, GpuBackend


@dataclass
class Components:
    engine: Engine
    backends: dict[str, GpuBackend]  # host name -> GPU state source
    executors: dict[str, Executor]  # host name -> executor
    store_path: str | None = None  # SQLite file; None -> ``config.storage.database``
    extras: dict[str, object] = field(default_factory=dict)  # free-form, for wiring/tests
