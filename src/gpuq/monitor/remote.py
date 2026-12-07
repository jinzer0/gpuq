"""GPU backend for SSH hosts: queries ``gpuq_agent.py gpus`` (PLAN §6.2)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import GpuRef, GpuSnapshot, ProcInfo
from gpuq.executor.remote import (
    DEFAULT_AGENT_PATH,
    AgentCallError,
    AgentClient,
    SshTransport,
    Transport,
    TransportError,
)

QUERY_TIMEOUT_S = 20.0


class RemoteGpuBackend:
    def __init__(
        self,
        host: str,
        hostname: str,
        agent_path: str = DEFAULT_AGENT_PATH,
        indices: Sequence[int] = (),
        transport: Transport | None = None,
        jobs_dir: str | None = None,
    ) -> None:
        self.host = host
        self.hostname = hostname
        self.indices = tuple(indices)
        self.client = AgentClient(transport or SshTransport(hostname), agent_path, jobs_dir)

    def _failed(self, index: int, error: str, ts: float) -> GpuSnapshot:
        return GpuSnapshot(
            ref=GpuRef(self.host, index),
            uuid=None,
            model="",
            total_mib=0,
            used_mib=0,
            free_mib=0,
            ok=False,
            ts=ts,
            error=error,
        )

    def snapshot(self) -> list[GpuSnapshot]:
        ts = time.time()
        arg = ",".join(str(i) for i in self.indices)
        try:
            data = self.client.call("gpus", "--indices", arg, timeout_s=QUERY_TIMEOUT_S)
        except TransportError as e:
            raise GpuqError(
                ErrorCode.HOST_UNREACHABLE,
                f"cannot query GPUs on {self.host}: {e}",
                "check `ssh <host>` works non-interactively; no new jobs are placed there",
            ) from e
        except AgentCallError as e:
            if e.code == "NVIDIA_SMI_MISSING":  # host is up, GPUs are not queryable
                return [self._failed(i, e.message, ts) for i in self.indices]
            raise GpuqError(
                ErrorCode.HOST_UNREACHABLE,
                f"GPU query on {self.host} failed: {e.code}: {e.message}",
                e.hint or None,
            ) from e
        by_index: dict[int, dict[str, Any]] = {int(g["index"]): g for g in data.get("gpus", [])}
        out: list[GpuSnapshot] = []
        for i in self.indices:
            g = by_index.get(i)
            if g is None:
                out.append(self._failed(i, f"GPU {i} missing from agent response", ts))
                continue
            if not g.get("ok", False):
                out.append(self._failed(i, str(g.get("error") or "query failed"), ts))
                continue
            procs = tuple(
                ProcInfo(
                    pid=int(p["pid"]),
                    used_mib=int(p.get("used_mib", 0)),
                    start_time=p.get("start_time"),
                    job_id=p.get("job_id"),
                )
                for p in g.get("processes", [])
            )
            out.append(
                GpuSnapshot(
                    ref=GpuRef(self.host, i),
                    uuid=g.get("uuid"),
                    model=str(g.get("name", "")),
                    total_mib=int(g["total_mib"]),
                    used_mib=int(g["used_mib"]),
                    free_mib=int(g["free_mib"]),
                    processes=procs,
                    ok=True,
                    ts=ts,
                )
            )
        return out
