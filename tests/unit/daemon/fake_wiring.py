"""Test-only wiring: ``GPUQ_WIRING=fake_wiring:build_components`` (PYTHONPATH must contain
tests/ and tests/unit/daemon/). Builds a daemon on fakes: two idle local GPUs."""

from __future__ import annotations

from fakes import FakeEngine, FakeExecutor, FakeGpuBackend, make_snapshot

from gpuq.config import Config
from gpuq.core.components import Components


def build_components(config: Config) -> Components:
    local = FakeGpuBackend(
        "local", [make_snapshot("local", 1, 183_359), make_snapshot("local", 2, 183_359)]
    )
    return Components(
        engine=FakeEngine(),
        backends={"local": local},
        executors={"local": FakeExecutor("local")},
    )
