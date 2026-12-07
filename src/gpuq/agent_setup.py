"""``gpuq agent-setup``: maintain the marker block in CLAUDE.md / AGENTS.md (PLAN §13A.7, §19.1).

The block is delimited by ``<!-- gpuq:begin vN -->`` ... ``<!-- gpuq:end -->`` (the version in
the begin marker is ``BLOCK_VERSION``). Running the setup twice yields the same file
(idempotent); a block whose content differs from the current one is reported as outdated by
``gpuq doctor`` and rewritten by ``gpuq agent-setup``. Files are only touched when the setup is
invoked explicitly.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from gpuq.contracts.errors import ErrorCode, GpuqError

BLOCK_VERSION = 1
BEGIN_RE = re.compile(r"<!--\s*gpuq:begin(?:\s+v(\d+))?\s*-->")
END_RE = re.compile(r"<!--\s*gpuq:end\s*-->")
FILES = {"claude": "CLAUDE.md", "agents": "AGENTS.md"}

_BODY = """\
## GPU jobs
All GPU work goes through `gpuq`. Never run GPU jobs directly (python, torchrun, nohup, ssh).
Run `gpuq` first to see current state and usage; `gpuq help agents` for the full policy.
Wait for jobs with `gpuq wait <ID>` in the background — do not poll."""


def render_block() -> str:
    return f"<!-- gpuq:begin v{BLOCK_VERSION} -->\n{_BODY}\n<!-- gpuq:end -->"


def project_root(cwd: str | Path | None = None) -> Path:
    """Git toplevel of ``cwd`` (or ``cwd`` itself outside a git repository)."""
    base = Path(cwd) if cwd else Path.cwd()
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=base,
            capture_output=True,
            text=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
        if r.returncode == 0 and r.stdout.strip():
            return Path(r.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return base


def find_block(text: str) -> tuple[int, int, int | None] | None:
    """(start, end, version) of the marker block, or None. Raises on an unterminated block."""
    b = BEGIN_RE.search(text)
    if not b:
        return None
    e = END_RE.search(text, b.end())
    if not e:
        raise GpuqError(
            ErrorCode.USAGE,
            "found '<!-- gpuq:begin -->' without a matching '<!-- gpuq:end -->'",
            hint="fix the markers by hand (or delete the broken block); then run gpuq agent-setup",
        )
    return b.start(), e.end(), int(b.group(1)) if b.group(1) else None


def block_status(text: str) -> str:
    """``missing`` | ``current`` | ``outdated``."""
    found = find_block(text)
    if found is None:
        return "missing"
    start, end, _ = found
    return "current" if text[start:end].strip() == render_block() else "outdated"


def apply_block(text: str) -> str:
    """Return ``text`` with the block inserted (appended) or replaced in place."""
    block = render_block()
    found = find_block(text)
    if found:
        start, end, _ = found
        return text[:start] + block + text[end:]
    if not text.strip():
        return block + "\n"
    return text.rstrip("\n") + "\n\n" + block + "\n"


@dataclass
class FileResult:
    path: str
    action: str  # created | added | updated | unchanged

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "action": self.action}


def targets(root: Path, claude: bool, agents: bool) -> list[Path]:
    """Files to maintain: explicit flags win; otherwise existing files, else CLAUDE.md."""
    if claude or agents:
        picked = []
        if claude:
            picked.append(root / FILES["claude"])
        if agents:
            picked.append(root / FILES["agents"])
        return picked
    existing = [root / n for n in FILES.values() if (root / n).exists()]
    return existing or [root / FILES["claude"]]


def setup(root: Path, *, claude: bool = False, agents: bool = False) -> list[FileResult]:
    results = []
    for path in targets(root, claude, agents):
        if path.exists():
            old = path.read_text(encoding="utf-8")
            new = apply_block(old)
            if new == old:
                action = "unchanged"
            else:
                action = "updated" if find_block(old) else "added"
                path.write_text(new, encoding="utf-8")
        else:
            path.write_text(apply_block(""), encoding="utf-8")
            action = "created"
        results.append(FileResult(str(path), action))
    return results


def check(root: Path) -> list[dict[str, str]]:
    """Doctor helper: one dict per CLAUDE.md/AGENTS.md: ``{name, level, message, hint}``."""
    checks: list[dict[str, str]] = []
    existing = [root / n for n in FILES.values() if (root / n).exists()]
    if not existing:
        checks.append(
            {
                "name": "agent-block",
                "level": "warn",
                "message": f"no CLAUDE.md or AGENTS.md in {root}",
                "hint": "run: gpuq agent-setup",
            }
        )
        return checks
    for path in existing:
        try:
            st = block_status(path.read_text(encoding="utf-8"))
        except GpuqError as e:
            checks.append(
                {
                    "name": f"agent-block:{path.name}",
                    "level": "error",
                    "message": e.message,
                    "hint": e.hint or "",
                }
            )
            continue
        if st == "current":
            checks.append(
                {
                    "name": f"agent-block:{path.name}",
                    "level": "ok",
                    "message": f"gpuq block is current (v{BLOCK_VERSION})",
                    "hint": "",
                }
            )
        else:
            msg = "gpuq block is missing" if st == "missing" else "gpuq block is outdated"
            checks.append(
                {
                    "name": f"agent-block:{path.name}",
                    "level": "warn",
                    "message": msg,
                    "hint": f"run: gpuq agent-setup  (in {root})",
                }
            )
    return checks
