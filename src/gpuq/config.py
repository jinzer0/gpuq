"""Configuration (PLAN §17). Loads ``configs/default.yaml`` semantics from code defaults,
then overlays ``~/.config/gpuq/config.yaml`` (or ``$GPUQ_CONFIG``).

Paths are expanded (``~``). Only values that can legitimately change are configurable;
invariants (PLAN §1.3) are hard-coded elsewhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import GpuRef, RetryPolicy, SchedulerParams

DEFAULT_CONFIG_PATH = "~/.config/gpuq/config.yaml"


@dataclass(frozen=True)
class GpuConfig:
    physical_index: int
    model: str
    uuid: str | None = None  # required for local GPUs (allowlist is UUID-verified)


@dataclass(frozen=True)
class HostConfig:
    name: str
    type: str  # "local" | "ssh"
    gpus: tuple[GpuConfig, ...]
    hostname: str | None = None  # ssh only
    safety_buffer_mib: int = 2048
    agent_path: str = "~/.local/share/gpuq/agent/gpuq_agent.py"  # ssh only
    enabled: bool = True

    def refs(self) -> tuple[GpuRef, ...]:
        return tuple(GpuRef(self.name, g.physical_index) for g in self.gpus)


@dataclass(frozen=True)
class ProjectHostConfig:
    enabled: bool = True
    working_directory: str | None = None
    python: str | None = None


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    hosts: dict[str, ProjectHostConfig]  # host name -> settings


@dataclass(frozen=True)
class SchedulerConfig:
    placement_policy: str = "unified_pool"
    poll_interval_s: float = 2.0
    remote_poll_interval_s: float = 5.0
    solver_timeout_s: float = 1.0
    drain_enabled: bool = True
    drain_wait_threshold_s: float = 6 * 3600
    stagger_stable_s: float = 20.0
    stagger_max_wait_s: float = 120.0
    host_preference: tuple[str, ...] = ("local",)

    def params(self) -> SchedulerParams:
        return SchedulerParams(
            placement_policy=self.placement_policy,  # type: ignore[arg-type]
            solver_timeout_s=self.solver_timeout_s,
            drain_enabled=self.drain_enabled,
            drain_after_s=self.drain_wait_threshold_s,
            stagger_stable_s=self.stagger_stable_s,
            stagger_max_wait_s=self.stagger_max_wait_s,
            host_preference=self.host_preference,
        )


@dataclass(frozen=True)
class MemoryConfig:
    reservation_margin: float = 0.10
    oom_retry: bool = True
    max_oom_retries: int = 1
    oom_reservation_multiplier: float = 1.25
    oom_patterns: tuple[str, ...] = (
        "OutOfMemoryError",
        "CUDA out of memory",
        "CUBLAS_STATUS_ALLOC_FAILED",
    )

    def retry_policy(self) -> RetryPolicy:
        return RetryPolicy(self.oom_retry, self.max_oom_retries, self.oom_reservation_multiplier)


@dataclass(frozen=True)
class MonitoringConfig:
    metrics_interval_s: float = 10.0
    metrics_retention_days: int = 30


@dataclass(frozen=True)
class StorageConfig:
    database: str = "~/.local/share/gpuq/jobs.db"
    jobs_dir: str = "~/.local/share/gpuq/jobs"
    socket: str = "~/.local/share/gpuq/gpuq.sock"
    lock_file: str = "~/.local/share/gpuq/daemon.lock"
    daemon_log: str = "~/.local/share/gpuq/daemon.log"
    job_retention_days: int = 30
    log_max_bytes_per_stream: int = 200 * 1024 * 1024


@dataclass(frozen=True)
class Config:
    hosts: dict[str, HostConfig]
    projects: dict[str, ProjectConfig] = field(default_factory=dict)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    source_path: str | None = None

    # ---- helpers
    def managed_gpus(self) -> tuple[GpuRef, ...]:
        return tuple(r for h in self.hosts.values() if h.enabled for r in h.refs())

    def project_hosts(self, project: str) -> frozenset[str]:
        """Hosts a project may run on. Local hosts: always (unless explicitly disabled).
        SSH hosts: only when ``projects.<p>.<host>.enabled`` is true (PLAN §9.3)."""
        pc = self.projects.get(project)
        allowed = set()
        for name, h in self.hosts.items():
            if not h.enabled:
                continue
            ph = pc.hosts.get(name) if pc else None
            if h.type == "local":
                if ph is None or ph.enabled:
                    allowed.add(name)
            elif ph is not None and ph.enabled:
                allowed.add(name)
        return frozenset(allowed)

    def path(self, value: str) -> Path:
        return Path(os.path.expanduser(value))


DEFAULT_HOSTS: dict[str, Any] = {
    "local": {
        "type": "local",
        "safety_buffer_mib": 2048,
        "gpus": [
            {
                "physical_index": 1,
                "model": "B200",
                "uuid": "GPU-a49aac58-1076-d753-e327-f428a83fc3ea",
            },
            {
                "physical_index": 2,
                "model": "B200",
                "uuid": "GPU-ef96b875-c754-c8ec-6ca5-1d8668842196",
            },
        ],
    },
    "rtx5090": {
        "type": "ssh",
        "hostname": "rtx5090",
        "safety_buffer_mib": 3072,
        "gpus": [{"physical_index": 0, "model": "RTX5090"}],
    },
}


def _err(msg: str) -> GpuqError:
    return GpuqError(ErrorCode.CONFIG_ERROR, msg, hint="fix ~/.config/gpuq/config.yaml")


def _build(cls: type, data: dict[str, Any] | None, renames: dict[str, str] | None = None):
    data = dict(data or {})
    for old, new in (renames or {}).items():
        if old in data:
            data[new] = data.pop(old)
    unknown = set(data) - set(cls.__dataclass_fields__)
    if unknown:
        raise _err(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    for k, v in list(data.items()):
        if isinstance(v, list):
            data[k] = tuple(v)
    return cls(**data)


def _parse_hosts(raw: dict[str, Any]) -> dict[str, HostConfig]:
    hosts: dict[str, HostConfig] = {}
    for name, h in raw.items():
        h = dict(h or {})
        gpus = tuple(_build(GpuConfig, g) for g in h.pop("gpus", []))
        if h.get("type") not in ("local", "ssh"):
            raise _err(f"host {name!r}: type must be 'local' or 'ssh'")
        if h["type"] == "local" and any(g.uuid is None for g in gpus):
            raise _err(f"host {name!r}: local GPUs need a uuid (allowlist verification)")
        hosts[name] = HostConfig(name=name, gpus=gpus, **h)
    return hosts


def _parse_projects(raw: dict[str, Any]) -> dict[str, ProjectConfig]:
    out: dict[str, ProjectConfig] = {}
    for name, p in (raw or {}).items():
        hosts = {hn: _build(ProjectHostConfig, hv) for hn, hv in (p or {}).items()}
        out[name] = ProjectConfig(name=name, hosts=hosts)
    return out


_SCHED_RENAMES = {
    "poll_interval_seconds": "poll_interval_s",
    "remote_poll_interval_seconds": "remote_poll_interval_s",
    "solver_timeout_seconds": "solver_timeout_s",
}
_MON_RENAMES = {"metrics_interval_seconds": "metrics_interval_s"}


def config_from_dict(data: dict[str, Any], source_path: str | None = None) -> Config:
    data = dict(data or {})
    sched_raw = dict(data.get("scheduler") or {})
    drain = sched_raw.pop("drain", None) or {}
    if "enabled" in drain:
        sched_raw["drain_enabled"] = drain["enabled"]
    if "wait_threshold_seconds" in drain:
        sched_raw["drain_wait_threshold_s"] = drain["wait_threshold_seconds"]
    stagger = sched_raw.pop("stagger", None) or {}
    if "stable_seconds" in stagger:
        sched_raw["stagger_stable_s"] = stagger["stable_seconds"]
    if "max_wait_seconds" in stagger:
        sched_raw["stagger_max_wait_s"] = stagger["max_wait_seconds"]
    cfg = Config(
        hosts=_parse_hosts(data.get("hosts") or DEFAULT_HOSTS),
        projects=_parse_projects(data.get("projects") or {}),
        scheduler=_build(SchedulerConfig, sched_raw, _SCHED_RENAMES),
        memory=_build(MemoryConfig, data.get("memory")),
        monitoring=_build(MonitoringConfig, data.get("monitoring"), _MON_RENAMES),
        storage=_build(StorageConfig, data.get("storage")),
        source_path=source_path,
    )
    if cfg.scheduler.placement_policy not in ("unified_pool", "local_first"):
        raise _err("scheduler.placement_policy must be unified_pool or local_first")
    return cfg


def load_config(path: str | None = None) -> Config:
    """Load config from ``path``, ``$GPUQ_CONFIG`` or the default location.
    A missing file yields built-in defaults."""
    p = Path(os.path.expanduser(path or os.environ.get("GPUQ_CONFIG") or DEFAULT_CONFIG_PATH))
    if not p.exists():
        return config_from_dict({}, source_path=None)
    try:
        data = yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError as e:
        raise _err(f"cannot parse {p}: {e}") from e
    return config_from_dict(data, source_path=str(p))
