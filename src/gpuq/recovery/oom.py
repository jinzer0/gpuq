"""OOM detection from stderr (PLAN §15.1). The exit code cannot identify an OOM."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

_MAX_EXCERPT = 5
_MAX_LINE = 300


def _matches(pattern: str, line: str) -> bool:
    try:
        return re.search(pattern, line) is not None
    except re.error:
        return pattern in line


def find_oom_lines(lines: Iterable[str], patterns: Iterable[str]) -> list[str]:
    """Lines matching any configured OOM pattern (regex, or literal if not a valid regex)."""
    pats = [p for p in patterns if p]
    out: list[str] = []
    for line in lines:
        if any(_matches(p, line) for p in pats):
            out.append(line if len(line) <= _MAX_LINE else line[:_MAX_LINE] + "...")
    return out


def is_oom(lines: Iterable[str], patterns: Iterable[str]) -> bool:
    return bool(find_oom_lines(lines, patterns))


def oom_excerpt(lines: Iterable[str], patterns: Iterable[str]) -> list[str]:
    """The last few matching lines (the failure is usually at the end)."""
    return find_oom_lines(lines, patterns)[-_MAX_EXCERPT:]


_MIB = {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0, "TiB": 1024.0 * 1024}
_TRIED = re.compile(r"Tried to allocate ([\d.]+) (KiB|MiB|GiB|TiB)")
_IN_USE = re.compile(r"this process has ([\d.]+) (KiB|MiB|GiB|TiB) memory in use")


def needed_mib(lines: Iterable[str]) -> int | None:
    """Lower bound of the job's need from PyTorch's OOM message: memory the process already
    held plus the allocation that failed. None if no such message (other frameworks)."""
    for line in reversed(list(lines)):
        tried = _TRIED.search(line)
        if tried is None:
            continue
        total = float(tried[1]) * _MIB[tried[2]]
        used = _IN_USE.search(line)
        if used is not None:
            total += float(used[1]) * _MIB[used[2]]
        return math.ceil(total)
    return None
