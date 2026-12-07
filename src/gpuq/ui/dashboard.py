"""Rich live view for ``gpuq status --watch`` in a TTY (PLAN §16). Humans only; simple on purpose.

Agents get ``status --watch --json`` (NDJSON) instead; that path lives in ``gpuq.cli``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.table import Table
from rich.text import Text

from gpuq.contracts.units import format_duration, format_mib


def build(d: dict[str, Any]) -> Group:
    """Renderable for one status snapshot."""
    t = Table(title="GPUs (reserved != used; effective free is what new jobs can get)")
    for col in (
        "GPU",
        "total",
        "used",
        "managed",
        "external",
        "reserved",
        "eff. free",
        "jobs",
        "notes",
    ):
        t.add_column(col, justify="left" if col in ("GPU", "notes") else "right")
    for g in d.get("gpus", []):
        notes = []
        if not g.get("ok", True):
            notes.append("UNAVAILABLE")
        if g.get("drained_for"):
            notes.append(f"drain->job {g['drained_for']}")
        if g.get("stagger_until_job"):
            notes.append(f"stagger job {g['stagger_until_job']}")
        t.add_row(
            g["gpu"],
            format_mib(g.get("total_mib")),
            format_mib(g.get("used_mib")),
            format_mib(g.get("managed_used_mib")),
            format_mib(g.get("external_used_mib")),
            format_mib(g.get("reserved_mib")),
            format_mib(g.get("effective_free_mib")),
            ",".join(str(i) for i in g.get("job_ids", [])) or "-",
            ", ".join(notes),
        )
    pt = Table(title="Projects")
    for col in ("project", "running", "pending", "blocked"):
        pt.add_column(col, justify="left" if col == "project" else "right")
    for p, c in sorted(d.get("project_counts", {}).items()):
        pt.add_row(p, str(c.get("running", 0)), str(c.get("pending", 0)), str(c.get("blocked", 0)))
    dm = d.get("daemon", {})
    foot = Text(
        f"daemon pid {dm.get('pid')} up {format_duration(dm.get('uptime_s'))}"
        + ("  RECOVERING (placement paused)" if dm.get("recovering") else "")
        + "   Ctrl-C to quit"
    )
    drains = [
        Text(f"drain: job {x['job_id']} on {', '.join(x.get('gpus', []))} ({x.get('reason')})")
        for x in d.get("drains", [])
    ]
    return Group(t, pt, *drains, foot)


def watch(poll: Callable[[], dict[str, Any]], interval_s: float = 2.0) -> None:
    """Refresh until interrupted. ``poll`` returns a StatusData dict (may raise GpuqError)."""
    console = Console()
    with Live(build(poll()), console=console, refresh_per_second=4, screen=False) as live:
        try:
            while True:
                time.sleep(interval_s)
                live.update(build(poll()))
        except KeyboardInterrupt:
            return
