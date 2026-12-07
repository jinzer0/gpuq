"""Periodic ``gpu_metrics`` rows (PLAN §14, §16): actual / managed / committed VRAM per GPU.

Reserved VRAM and actual usage are separate columns (never conflated)."""

from __future__ import annotations

from collections.abc import Sequence

from gpuq.contracts.ipc import GpuStatus
from gpuq.database import Database

PRUNE_EVERY_S = 3600.0


class MetricsRecorder:
    def __init__(self, db: Database, interval_s: float, retention_days: float) -> None:
        self.db = db
        self.interval_s = interval_s
        self.retention_s = retention_days * 86400.0
        self._last_record: float | None = None
        self._last_prune: float | None = None

    def maybe_record(self, now: float, gpus: Sequence[GpuStatus]) -> bool:
        """Store one row per GPU if ``interval_s`` has passed. Returns True if recorded."""
        if self._last_record is not None and now - self._last_record < self.interval_s:
            return False
        self._last_record = now
        rows = [
            (
                now,
                g["host"],
                g["index"],
                int(g["ok"]),
                g["total_mib"],
                g["used_mib"],
                g["managed_used_mib"],
                g["reserved_mib"],
                g["pending_reservation_mib"],
                g["effective_free_mib"],
            )
            for g in gpus
        ]
        if rows:
            self.db.insert_metrics(rows)
        if self._last_prune is None or now - self._last_prune >= PRUNE_EVERY_S:
            self._last_prune = now
            self.db.prune_metrics(now - self.retention_s)
        return True
