"""Unit parsing/formatting (PLAN §13A.1a: lenient input, explicit suffixes).

* Memory: ``40G``, ``40g``, ``40GB``, ``40GiB``, ``40 G``, ``1.5T``, ``512M`` -> MiB.
  All suffixes are binary (G = GiB). A bare number is rejected (ambiguous unit).
* Duration: ``90s``, ``30m``, ``6h``, ``1h30m``, ``2d`` -> seconds. Bare number rejected.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime

from gpuq.contracts.errors import ErrorCode, GpuqError

_MEM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt])(?:i?b)?\s*$", re.IGNORECASE)
_MEM_FACTOR_MIB = {"k": 1 / 1024, "m": 1, "g": 1024, "t": 1024 * 1024}

_DUR_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([smhd])", re.IGNORECASE)
_DUR_FACTOR = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_mib(text: str) -> int:
    """Parse a memory size into integer MiB (rounded up)."""
    m = _MEM_RE.match(text or "")
    if not m:
        raise GpuqError(
            ErrorCode.INVALID_VRAM,
            f"invalid memory size {text!r}",
            hint="use a number with a unit suffix, e.g. 40G, 512M, 1.5T (G = GiB)",
        )
    value = float(m.group(1)) * _MEM_FACTOR_MIB[m.group(2).lower()]
    return int(math.ceil(value))


def format_mib(mib: int | float | None) -> str:
    """Human form: ``40960 -> '40.0G'``, ``512 -> '512M'``, ``None -> '-'``."""
    if mib is None:
        return "-"
    if abs(mib) >= 1024:
        return f"{mib / 1024:.1f}G"
    return f"{int(round(mib))}M"


def parse_duration(text: str) -> float:
    """Parse ``1h30m`` style durations into seconds."""
    s = (text or "").strip()
    parts = _DUR_PART_RE.findall(s)
    if not parts or _DUR_PART_RE.sub("", s).strip():
        raise GpuqError(
            ErrorCode.INVALID_DURATION,
            f"invalid duration {text!r}",
            hint="use a unit suffix, e.g. 90s, 30m, 6h, 1h30m",
        )
    return sum(float(n) * _DUR_FACTOR[u.lower()] for n, u in parts)


def format_duration(seconds: float | None) -> str:
    """``8000 -> '2h13m'``, ``75 -> '1m15s'``, ``42 -> '42s'``, ``None -> '-'``."""
    if seconds is None:
        return "-"
    s = int(max(0, seconds))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if d:
        return f"{d}d{h}h"
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def iso_utc(ts: float | None) -> str | None:
    """Epoch seconds -> ISO 8601 UTC with 'Z' (second precision)."""
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
