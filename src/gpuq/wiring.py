"""Production wiring: builds the daemon's components from the config (coordinator-owned).

``gpuq.daemon`` imports this lazily and calls ``build_components(config)`` unless
``GPUQ_WIRING`` points elsewhere (tests).

Adapters added here:
* ``RetryAwareExecutor`` — a retried job reuses its id; before relaunching, the finished
  previous run's directory is rotated to ``failed/<id>.a<k>`` (logs kept, launch not mistaken for a
  duplicate). See ``gpuq.contracts.jobdir.rotate_job_dir``.
* ``RemoteProjectExecutor`` — PLAN §9.3: maps the submitter's cwd/python to the project's
  remote paths and never forwards host-specific local env (PATH, CONDA_*, HOME, ...); the
  remote agent fills host basics from its own login environment.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from gpuq.config import Config, HostConfig
from gpuq.contracts.models import GpuRef, Job, LaunchResult
from gpuq.contracts.secrets import is_secret_name
from gpuq.core.components import Components

# Env vars forwarded to remote hosts (besides secrets, which are always forwarded).
REMOTE_ENV_PREFIXES: tuple[str, ...] = (
    "HF_",
    "HUGGING",
    "TRANSFORMERS_",
    "WANDB_",
    "TORCH",
    "PYTORCH_",
    "NCCL_",
    "OMP_",
    "MKL_",
    "TOKENIZERS_",
    "VLLM_",
    "OPENAI_",
    "ANTHROPIC_",
    "GPUQ_",
    "CUDA_",
)
REMOTE_ENV_NAMES: frozenset[str] = frozenset({"PYTHONUNBUFFERED", "PYTHONHASHSEED", "SEED"})


class _Delegating:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.host = inner.host

    def __getattr__(self, name: str) -> Any:  # status, cancel, read_logs, ...
        return getattr(self.inner, name)


class RetryAwareExecutor(_Delegating):
    def launch(self, job: Job, gpus: Sequence[GpuRef], env: dict[str, str]) -> LaunchResult:
        st = self.inner.status(job.id)
        if st.state in ("exited", "gone"):
            self.inner.rotate(job.id)  # no-op if there is no directory
        return self.inner.launch(job, gpus, env)


def remote_env(env: dict[str, str], python: str | None) -> dict[str, str]:
    out = {
        k: v
        for k, v in env.items()
        if is_secret_name(k) or k in REMOTE_ENV_NAMES or k.startswith(REMOTE_ENV_PREFIXES)
    }
    if python and os.path.isabs(python):
        out["PATH"] = f"{os.path.dirname(python)}:/usr/local/bin:/usr/bin:/bin"
    return out


def remote_cwd(cwd: str, local_wd: str | None, remote_wd: str | None) -> str:
    if remote_wd:
        if local_wd:
            local_wd = os.path.normpath(os.path.expanduser(local_wd))
            norm = os.path.normpath(cwd)
            if norm == local_wd or norm.startswith(local_wd + os.sep):
                return os.path.join(remote_wd, os.path.relpath(norm, local_wd))
        return remote_wd
    return cwd


class RemoteProjectExecutor(_Delegating):
    def __init__(self, inner: Any, config: Config) -> None:
        super().__init__(inner)
        self.config = config

    def launch(self, job: Job, gpus: Sequence[GpuRef], env: dict[str, str]) -> LaunchResult:
        pc = self.config.projects.get(job.spec.project)
        ph = pc.hosts.get(self.host) if pc else None
        lh = pc.hosts.get("local") if pc else None
        python = ph.python if ph else None
        command = list(job.spec.command)
        if python and command and command[0] in ("python", "python3"):
            command[0] = python
        cwd = remote_cwd(
            job.spec.cwd,
            lh.working_directory if lh else None,
            ph.working_directory if ph else None,
        )
        mapped = replace(job, spec=replace(job.spec, command=tuple(command), cwd=cwd))
        return self.inner.launch(mapped, gpus, remote_env(env, python))


def _local_backend(host: HostConfig) -> Any:
    from gpuq.monitor.nvml import NvmlBackend

    return NvmlBackend(host)


def build_components(config: Config) -> Components:
    from gpuq.executor.local import LocalExecutor
    from gpuq.executor.remote import RemoteExecutor
    from gpuq.monitor.remote import RemoteGpuBackend
    from gpuq.scheduler.engine import CpSatEngine

    backends: dict[str, Any] = {}
    executors: dict[str, Any] = {}
    log_max = config.storage.log_max_bytes_per_stream
    for name, host in config.hosts.items():
        if not host.enabled:
            continue
        if host.type == "local":
            backends[name] = _local_backend(host)
            executors[name] = RetryAwareExecutor(
                LocalExecutor(config.path(config.storage.jobs_dir), log_max, host=name)
            )
        else:
            hostname = host.hostname or name
            backends[name] = RemoteGpuBackend(
                name, hostname, host.agent_path, [g.physical_index for g in host.gpus]
            )
            executors[name] = RetryAwareExecutor(
                RemoteProjectExecutor(
                    RemoteExecutor(name, hostname, host.agent_path, log_max_bytes=log_max),
                    config,
                )
            )
    return Components(engine=CpSatEngine(), backends=backends, executors=executors)
