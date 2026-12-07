"""Log reading for ``gpuq logs`` (PLAN section 13A.6).

* Efficient tail: reads blocks from the end of the file (bounded by ``MAX_TAIL_BYTES``).
* ``grep`` is a case-sensitive *substring* match applied to the displayed line (after
  progress-bar collapsing unless ``raw``); the whole file is scanned.
* ``raw=False`` collapses carriage-return progress bars (``a\\rb\\rc`` -> ``c``; ``\\r\\n``
  is a normal line end) and cuts lines longer than ``MAX_LINE_CHARS``.
* ``file_truncated`` is True when the shim's ``<stream>.truncated`` marker exists.
"""

from __future__ import annotations

import os
from collections import deque

from gpuq.contracts.models import LogChunk

MAX_LINE_CHARS = 2000
BLOCK = 1 << 20
MAX_TAIL_BYTES = 64 << 20  # upper bound on bytes read for a tail (single giant line case)
SUGGESTED_TAIL = 2000


def _clean_line(raw: bytes, collapse: bool) -> str:
    """One physical line (without its ``\\n``) -> display text."""
    if raw.endswith(b"\r"):
        raw = raw[:-1]
    if collapse and b"\r" in raw:
        parts = [p for p in raw.split(b"\r") if p]
        raw = parts[-1] if parts else b""
    text = raw.decode("utf-8", errors="replace")
    if collapse and len(text) > MAX_LINE_CHARS:
        text = text[:MAX_LINE_CHARS] + f" ...[{len(text) - MAX_LINE_CHARS} more chars cut]"
    return text


def _count_newlines(f, upto: int) -> int:
    f.seek(0)
    left = upto
    n = 0
    while left > 0:
        chunk = f.read(min(BLOCK, left))
        if not chunk:
            break
        n += chunk.count(b"\n")
        left -= len(chunk)
    return n


def _tail(path: str, n: int | None, collapse: bool) -> tuple[list[str], int]:
    """Last ``n`` lines (all if None) and the number of lines before them."""
    with open(path, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        if size == 0:
            return [], 0
        pos = size
        chunks: list[bytes] = []
        newlines = 0
        read = 0
        while pos > 0:
            if n is not None and newlines > n:
                break
            if n is not None and read >= MAX_TAIL_BYTES:
                break
            step = min(BLOCK, pos)
            pos -= step
            f.seek(pos)
            data = f.read(step)
            chunks.append(data)
            newlines += data.count(b"\n")
            read += step
        buf = b"".join(reversed(chunks))
        pieces = buf.split(b"\n")
        unterminated = pieces[-1] != b""
        if not unterminated:
            pieces.pop()
        if pos > 0 and len(pieces) > 1:
            pieces = pieces[1:]  # first piece is cut mid-line
        total = _count_newlines(f, pos) + buf.count(b"\n") + (1 if unterminated else 0)
    if n is not None:
        pieces = pieces[-n:] if n > 0 else []
    lines = [_clean_line(p, collapse) for p in pieces]
    return lines, max(0, total - len(lines))


def _grep(path: str, pattern: str, n: int | None, collapse: bool) -> tuple[list[str], int]:
    keep: deque[str] = deque(maxlen=n if n is not None else None)
    matches = 0
    with open(path, "rb") as f:
        for raw in f:
            line = _clean_line(raw.rstrip(b"\n"), collapse)
            if pattern in line:
                matches += 1
                keep.append(line)
    return list(keep), matches - len(keep)


def read_log(
    path: str | os.PathLike[str],
    tail: int | None = 50,
    grep: str | None = None,
    raw: bool = False,
    job_id: int | None = None,
    stream: str = "stdout",
) -> LogChunk:
    """Read the last ``tail`` lines of a log (``None`` = everything), optionally filtered.

    ``job_id``/``stream`` only shape the human hint in ``LogChunk.note``.
    A missing file yields an empty chunk.
    """
    path = os.fspath(path)
    truncated_file = os.path.exists(path + ".truncated")
    try:
        if grep:
            lines, omitted = _grep(path, grep, tail, collapse=not raw)
        else:
            lines, omitted = _tail(path, tail, collapse=not raw)
    except FileNotFoundError:
        return LogChunk(lines=(), file_truncated=False)

    notes: list[str] = []
    if omitted > 0:
        what = "more matching lines" if grep else "more lines"
        base = f"gpuq logs {job_id}" if job_id is not None else "gpuq logs <id>"
        extra = " --stderr" if stream == "stderr" else ""
        bigger = SUGGESTED_TAIL if (tail or 0) < SUGGESTED_TAIL else (tail or 0) * 2
        notes.append(f"... {omitted:,} {what} ({base} --tail {bigger}{extra})")
    if truncated_file:
        notes.append("[log exceeded the size cap; oldest output was dropped]")
    return LogChunk(
        lines=tuple(lines),
        truncated_lines=omitted,
        file_truncated=truncated_file,
        note=" ".join(notes) or None,
    )
