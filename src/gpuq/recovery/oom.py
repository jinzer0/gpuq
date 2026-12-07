"""OOM detection from stderr (PLAN §15.1). The exit code cannot identify an OOM."""

from __future__ import annotations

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
