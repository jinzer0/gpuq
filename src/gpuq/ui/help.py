"""Agent-oriented help: quickstart, per-command help, ``help --json`` schema, agent policy.

Command names, arguments, options, types, defaults and one-line help are read from the
Typer/Click command definitions (``introspect``), so they cannot drift from the code. Only
examples, common mistakes and per-command exit-code notes live here (``COMMAND_DOCS``).
"""

# ruff: noqa: E501 - user-facing text lines are kept on one line each

from __future__ import annotations

import difflib
from collections.abc import Iterable
from typing import Any

from gpuq import SCHEMA_VERSION, __version__
from gpuq.contracts.errors import ErrorCode, ExitCode, exit_code_for
from gpuq.contracts.models import JobState
from gpuq.contracts.units import format_mib
from gpuq.ui.output import with_schema

QUICKSTART_MAX_LINES = 60

EXIT_CODES: dict[int, str] = {
    0: "success (wait/run: job COMPLETED)",
    1: "job failed (wait/run: FAILED, OOM, CANCELLED or DEPENDENCY_FAILED)",
    2: "timeout (wait/run: the job keeps running; wait again with `gpuq wait ID`)",
    3: "usage error (bad option/value, missing `--`)",
    4: "not found (unknown job ID, profile, host)",
    5: "daemon unreachable or internal error",
}

ENV_VARS: dict[str, str] = {
    "GPUQ_OUTPUT": "set to 'json' to make every command print JSON (same as --json)",
    "GPUQ_CONFIG": "path of the config file (default ~/.config/gpuq/config.yaml)",
}

AGENTS_POLICY = """\
# GPU Experiment Execution Policy

All GPU experiments must be submitted through the centralized gpuq scheduler.

## Submission
- Never launch GPU experiments directly (python, torchrun, nohup, ssh).
- Submit: gpuq submit --project NAME --vram GPU_PEAK_VRAM -- COMMAND
- Use --vram auto only when a profile for this experiment exists.
- For a new experiment, estimate --vram as peak VRAM per GPU:
  weights (params x bytes/param) + gradients + optimizer state (Adam fp32 ~ 8 bytes/param)
  + activations (grows with batch x seq_len) + ~1-2G CUDA context/allocator overhead.
  For inference-only, count weights + KV cache + overhead. Round up modestly; do not pad wildly.
- After a job finishes, check "peak X / declared Y" in `gpuq wait`/`gpuq show` and use it
  to set --vram (or --vram auto) next time.
- Use `gpuq run` only for short checks (< 9 minutes); use submit + wait otherwise.
- Use --urgent ONLY when the user explicitly asks for that job to run first.
- Submit independent experiments together. Use --after-ok for dependent ones.
- Use --idempotency-key when a submit might be retried.
- Programs that preallocate GPU memory at startup hold that amount regardless of model size:
  declare the preallocated amount as --vram.

## Waiting
- Wait with `gpuq wait ID` run in the background (run_in_background); do not poll.
- Exit codes: 0 completed, 1 failed/oom/cancelled/dependency_failed, 2 timeout.

## OOM Handling (agent decides)
- Default: one automatic retry with 1.25x reservation.
- Use --no-retry if a re-run could overwrite or corrupt results.
- After a final OOM, read `gpuq show ID --json`; retry with `gpuq retry ID --vram X`
  only if the observed peak justifies it.
- Never reduce batch size, model size, dataset size, or precision without user approval.

## Restrictions
- Do not select physical GPU indices, poll GPU availability, or implement placement loops.
- Do not terminate other users' processes.
"""

_SUBMIT_COMMON_MISTAKES = [
    "forgetting `--` before the command (everything after `--` is run verbatim)",
    "--vram without a unit (use 40G, 512M); it is the peak per GPU, not the total",
    "picking GPU indices or exporting CUDA_VISIBLE_DEVICES yourself (gpuq assigns GPUs)",
    "declaring the model size for a program that preallocates GPU memory "
    "(declare the preallocated amount)",
    "re-submitting after a lost reply without --idempotency-key creates a duplicate job",
]

# Per-command extras (examples / mistakes / exit codes). Names, options and help text are NOT
# repeated here: they come from the command definitions.
COMMAND_DOCS: dict[str, dict[str, Any]] = {
    "submit": {
        "usage_suffix": "-- COMMAND...",
        "examples": [
            "gpuq submit --vram 40G --name exp1 -- python train.py --epochs 3",
            "gpuq submit --gpus 2 --vram 60G -- torchrun --nproc_per_node=2 train.py",
            "gpuq submit --vram 40G --after-ok 1001,1002 -- python analysis.py",
        ],
        "exit_codes": {
            0: "submitted (or queued)",
            3: "usage error",
            4: "unknown host/dependency",
            5: "daemon unavailable",
        },
        "common_mistakes": _SUBMIT_COMMON_MISTAKES,
    },
    "run": {
        "usage_suffix": "-- COMMAND...",
        "examples": [
            "gpuq run --vram 4G -- python -c 'import torch; print(torch.cuda.is_available())'",
            "gpuq run --vram 8G --timeout 5m -- python train.py --max-steps 1",
        ],
        "exit_codes": {
            0: "job COMPLETED",
            1: "job failed",
            2: "timeout: job keeps running, see `gpuq wait ID`",
            3: "usage error",
            5: "daemon unavailable",
        },
        "common_mistakes": [
            "using run for long jobs (use submit + wait; the Bash tool limit is ~10 minutes)",
            "expecting Ctrl-C to cancel: it only stops waiting; cancel with `gpuq cancel ID`",
            *_SUBMIT_COMMON_MISTAKES[:2],
        ],
    },
    "wait": {
        "examples": [
            "gpuq wait 1001            # run this in the background, do not poll",
            "gpuq wait 1001 1002 --timeout 6h",
            "gpuq wait 1001 1002 --any",
        ],
        "exit_codes": {
            0: "all COMPLETED",
            1: "some job FAILED/OOM/CANCELLED/DEPENDENCY_FAILED",
            2: "timeout (jobs keep running)",
            4: "unknown job ID",
        },
        "common_mistakes": [
            "polling `gpuq status` in a loop instead of one background `gpuq wait`",
            "giving --timeout without a unit (use 30m, 6h)",
        ],
    },
    "status": {
        "examples": [
            "gpuq status",
            "gpuq status --project my-repo",
            "gpuq status --watch --json   # NDJSON stream",
        ],
        "common_mistakes": [
            "polling status to decide where to run: just submit, gpuq places the job"
        ],
    },
    "queue": {
        "examples": ["gpuq queue", "gpuq queue --project my-repo"],
        "common_mistakes": ["queue lists only waiting jobs; use `gpuq jobs` for running ones too"],
    },
    "jobs": {
        "examples": [
            "gpuq jobs --project my-repo",
            "gpuq jobs --state RUNNING,PENDING",
            "gpuq jobs --json",
        ],
        "common_mistakes": ["state names are upper case (RUNNING, PENDING, OOM ...)"],
    },
    "show": {
        "examples": ["gpuq show 1001", "gpuq show 1001 --full", "gpuq show 1001 --json"],
        "exit_codes": {0: "ok", 4: "unknown job ID"},
        "common_mistakes": [
            "for a failed job read the stderr tail and OOM block shown by default before retrying"
        ],
    },
    "logs": {
        "examples": [
            "gpuq logs 1001 --tail 50",
            "gpuq logs 1001 --grep Traceback --stderr",
            "gpuq logs 1001 -f",
        ],
        "exit_codes": {0: "ok", 4: "unknown job ID"},
        "common_mistakes": [
            "asking for the whole log: use --tail/--grep to save tokens",
            "tqdm bars are collapsed; use --raw for the original",
        ],
    },
    "cancel": {
        "examples": [
            "gpuq cancel 1001",
            "gpuq cancel 1001 1002",
            "gpuq cancel --project my-repo --all",
        ],
        "common_mistakes": [
            "--all needs --project (no prompt, no implicit scope)",
            "cancelling twice is fine (idempotent)",
        ],
    },
    "retry": {
        "examples": ["gpuq retry 1001", "gpuq retry 1001 --vram 56G"],
        "common_mistakes": [
            "retrying a RUNNING job (INVALID_STATE); only finished jobs can be retried",
            "retrying OOM without raising --vram",
        ],
    },
    "urgent": {
        "examples": ["gpuq urgent 1002"],
        "common_mistakes": ["use only when the user explicitly asked for this job to run first"],
    },
    "explain": {
        "examples": ["gpuq explain 1024"],
        "common_mistakes": ["only meaningful for PENDING/BLOCKED jobs; do not poll it"],
    },
    "history": {
        "examples": ["gpuq history --project my-repo --since 24h", "gpuq history -n 20"],
    },
    "profiles": {
        "examples": ["gpuq profiles --project my-repo"],
        "common_mistakes": [
            "--vram auto needs a profile from an earlier successful run with the same --name/--profile-key"
        ],
    },
    "doctor": {
        "examples": ["gpuq doctor", "gpuq doctor --json"],
        "exit_codes": {0: "no errors", 1: "a check failed", 5: "daemon unreachable"},
    },
    "daemon": {
        "usage_suffix": "start|stop|status",
        "examples": [
            "gpuq daemon status",
            "gpuq daemon start",
            "gpuq daemon stop   # running jobs keep running",
        ],
    },
    "agent-setup": {
        "examples": [
            "gpuq agent-setup claude   # CLAUDE.md (Claude Code)",
            "gpuq agent-setup codex    # AGENTS.md (Codex and other AGENTS.md readers)",
            "gpuq agent-setup all      # both",
            "gpuq agent-setup          # refresh existing blocks after upgrading gpuq",
        ],
        "common_mistakes": [
            "run it from inside the project (git root); it edits CLAUDE.md/AGENTS.md there"
        ],
    },
    "remote-install": {
        "examples": [
            "gpuq remote-install rtx5090          # host name from the config",
            "gpuq remote-install user@server --dir .local/share/gpuq/agent",
        ],
        "common_mistakes": [
            "re-run it after upgrading gpuq: the agent must match the local version",
        ],
    },
    "help": {
        "examples": ["gpuq help", "gpuq help submit", "gpuq help agents", "gpuq help --json"],
    },
}


# --------------------------------------------------------------------------- introspection


def _jsonable_default(v: Any) -> Any:
    if v is None or isinstance(v, bool | int | float | str):
        return v
    if isinstance(v, list | tuple):
        return [_jsonable_default(x) for x in v]
    return None


def _type_name(p: Any) -> str:
    """Type label (int/float/text/bool/...) across Click-based and newer Typer parameter classes."""
    names = {"integer": "int", "float": "float", "text": "text", "string": "text", "str": "text"}
    t = getattr(p, "type", None)
    raw = getattr(t, "name", None)
    if raw is None and callable(getattr(p, "bare_type", None)):
        try:
            raw = str(p.bare_type())
        except Exception:
            raw = None
    raw = (raw or "text").strip()
    if raw.startswith("list[") and raw.endswith("]"):
        raw = raw[5:-1]
    return names.get(raw, raw)


def param_info(p: Any) -> dict[str, Any]:
    kind = getattr(p, "param_type_name", "option")
    if kind == "argument":
        return {
            "kind": "argument",
            "name": (
                p.human_readable_name if hasattr(p, "human_readable_name") else p.name
            ).upper(),
            "type": _type_name(p),
            "required": bool(p.required),
            "multiple": getattr(p, "nargs", 1) == -1,
            "help": getattr(p, "help", None) or "",
        }
    is_flag = bool(getattr(p, "is_flag", False))
    return {
        "kind": "option",
        "names": [*p.opts, *getattr(p, "secondary_opts", [])],
        "type": "flag" if is_flag else _type_name(p),
        "required": bool(p.required),
        "multiple": bool(getattr(p, "multiple", False)),
        "default": _jsonable_default(getattr(p, "default", None)),
        "help": getattr(p, "help", None) or "",
    }


def _short_help(cmd: Any) -> str:
    text = (getattr(cmd, "help", None) or "").strip()
    return text.split("\n\n")[0].replace("\n", " ").strip()


def command_info(name: str, cmd: Any, prefix: str = "") -> dict[str, Any]:
    docs = COMMAND_DOCS.get(prefix + name) or COMMAND_DOCS.get(name, {})
    params = [param_info(p) for p in cmd.params if not getattr(p, "hidden", False)]
    info: dict[str, Any] = {
        "name": prefix + name,
        "help": _short_help(cmd),
        "usage": usage_line(prefix + name, cmd),
        "arguments": [p for p in params if p["kind"] == "argument"],
        "options": [p for p in params if p["kind"] == "option"],
        "examples": list(docs.get("examples", [])),
        "exit_codes": {
            str(k): v for k, v in {**EXIT_CODES_BRIEF, **docs.get("exit_codes", {})}.items()
        },
        "common_mistakes": list(docs.get("common_mistakes", [])),
    }
    return info


EXIT_CODES_BRIEF: dict[int, str] = {0: "success", 3: "usage error", 5: "daemon unavailable"}


def usage_line(name: str, cmd: Any) -> str:
    parts = ["gpuq", name]
    if any(getattr(p, "param_type_name", "") == "option" for p in cmd.params):
        parts.append("[OPTIONS]")
    for p in cmd.params:
        if getattr(p, "param_type_name", "") == "argument":
            n = p.name.upper()
            if getattr(p, "nargs", 1) == -1:
                n += "..."
            parts.append(n if p.required else f"[{n}]")
    suffix = COMMAND_DOCS.get(name, {}).get("usage_suffix")
    if suffix:
        parts.append(suffix)
    return " ".join(parts)


def iter_commands(group: Any) -> Iterable[tuple[str, Any]]:
    """Yield (name, command) for top-level commands and ``daemon <sub>`` subcommands."""
    for name in sorted(group.commands):
        cmd = group.commands[name]
        if hasattr(cmd, "commands"):
            for sub in sorted(cmd.commands):
                yield f"{name} {sub}", cmd.commands[sub]
        else:
            yield name, cmd


def all_command_infos(group: Any) -> list[dict[str, Any]]:
    infos = []
    for name in group.commands:
        cmd = group.commands[name]
        if hasattr(cmd, "commands"):
            info = command_info(name, cmd)
            info["subcommands"] = [
                command_info(s, c, prefix=f"{name} ") for s, c in sorted(cmd.commands.items())
            ]
            infos.append(info)
        else:
            infos.append(command_info(name, cmd))
    return infos


def help_schema(group: Any) -> dict[str, Any]:
    """Machine-readable schema for ``gpuq help --json`` (schema_version included by caller)."""
    return {
        "gpuq_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "commands": all_command_infos(group),
        "states": [s.value for s in JobState],
        "exit_codes": {str(k): v for k, v in EXIT_CODES.items()},
        "error_codes": [{"code": c.value, "exit_code": int(exit_code_for(c))} for c in ErrorCode],
        "env": ENV_VARS,
        "json_conventions": {
            "schema_version": "every JSON document carries schema_version",
            "memory": "integer MiB in *_mib keys; a human sibling '<prefix>_h' (e.g. reserved_h: '45.0G') is added",
            "durations": "seconds in *_s keys; human sibling '<prefix>_h' (e.g. waiting_h: '2h13m')",
            "timestamps": "ISO 8601 UTC strings in *_at keys",
            "gpus": "host:index strings, e.g. local:1",
            "errors": '{"error": {"code", "message", "hint"}} on stdout with --json (text: stderr)',
            "streams": "NDJSON, one object per line",
        },
    }


def help_json(group: Any) -> dict[str, Any]:
    return with_schema(help_schema(group))


# --------------------------------------------------------------------------- text help


def command_names(group: Any) -> list[str]:
    return sorted(group.commands)


def suggest(word: str, choices: Iterable[str]) -> list[str]:
    return difflib.get_close_matches(word, list(choices), n=3, cutoff=0.6)


def _wrap_names(names: list[str], indent: str, width: int = 78) -> list[str]:
    lines, cur = [], indent
    for n in names:
        if len(cur) + len(n) + 1 > width and cur.strip():
            lines.append(cur.rstrip())
            cur = indent
        cur += n + " "
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def render_quickstart(group: Any, status: dict[str, Any] | None, project: str) -> list[str]:
    """The ``gpuq`` / ``gpuq help`` text: at most ``QUICKSTART_MAX_LINES`` lines, no color."""
    L = ["gpuq - shared GPU job queue. Submit GPU jobs here; never run them directly.", ""]
    L.append("STATE")
    if status is None:
        L.append(
            "  daemon: not running (starts automatically on submit/run; or: gpuq daemon start)"
        )
        L.append(f"  project '{project}' (from git/cwd): state unknown while the daemon is down")
    else:
        up = status.get("daemon", {})
        L.append(
            "  daemon: running"
            + (" (recovering: placement paused)" if up.get("recovering") else "")
        )
        gpus = status.get("gpus", [])
        for g in gpus[:8]:
            if not g.get("ok", True):
                L.append(f"  {g['gpu']}  UNAVAILABLE")
                continue
            L.append(
                f"  {g['gpu']}  free {format_mib(g.get('free_mib'))}, "
                f"effective free {format_mib(g.get('effective_free_mib'))} of {format_mib(g.get('total_mib'))}"
            )
        if len(gpus) > 8:
            L.append(f"  ... {len(gpus) - 8} more GPUs (gpuq status)")
        if gpus:
            L.append(
                "  (effective free = free - unused reservations - safety buffer: what a new job gets)"
            )
        c = status.get("project_counts", {}).get(project) or {}
        L.append(
            f"  project '{project}' (from git/cwd): {c.get('running', 0)} running, {c.get('pending', 0)} pending"
        )
    hosts = (
        "|".join(dict.fromkeys(str(g["gpu"]).split(":")[0] for g in (status or {}).get("gpus", [])))
        or "HOST"
    )
    L += [
        "",
        "WORKFLOW",
        "  1. gpuq submit --vram 40G -- python train.py   # `--` is required",
        "     --vram = peak VRAM per GPU incl. ~0.5-1G CUDA context; reserved = vram x (1 + margin 0.10)",
        "     local jobs use your current env (PATH/conda: bare `python` works) and cwd; remote: see config",
        "  2. gpuq wait <ID>     run in the background; exit 0=ok 1=failed 2=timeout",
        "  3. gpuq show <ID>     gpuq logs <ID> --tail 50",
        "  Pending too long? gpuq explain <ID>.   Short check (<9m): gpuq run --vram 4G -- python smoke.py",
        "",
        f"KEY OPTIONS  --gpus N  --vram auto  --after-ok ID,..  --host {hosts}  --name N",
        "             --margin F (extra reserved fraction, default 0.10)  --no-retry  --dry-run  --json",
        "             --idempotency-key K",
        "",
        "RULES   don't pick GPU indices - don't poll - don't shrink batch/model/precision",
        "        --vram = what the process holds on the GPU (preallocating programs: that amount)",
        "",
        "COMMANDS",
        *_wrap_names(command_names(group), "  "),
        "",
        "MORE    gpuq help <command> | gpuq help --json | gpuq help agents",
    ]
    return L


def render_command_help(name: str, cmd: Any) -> list[str]:
    info = command_info(name, cmd)
    L = [f"gpuq {name} - {info['help']}", "", f"USAGE  {info['usage']}"]
    if info["arguments"]:
        L += ["", "ARGUMENTS"]
        for a in info["arguments"]:
            req = "required" if a["required"] else "optional"
            L.append(
                f"  {a['name']}  ({a['type']}, {req}{', repeatable' if a['multiple'] else ''})  {a['help']}".rstrip()
            )
    if info["options"]:
        L += ["", "OPTIONS"]
        for o in info["options"]:
            names = ", ".join(o["names"])
            typ = "" if o["type"] == "flag" else f" <{o['type']}>"
            dflt = o["default"]
            d = (
                f"  [default: {dflt}]"
                if dflt not in (None, False, "", []) and o["type"] != "flag"
                else ""
            )
            L.append(f"  {names}{typ}  {o['help']}{d}".rstrip())
    if info["examples"]:
        L += ["", "EXAMPLES", *[f"  {e}" for e in info["examples"]]]
    L += ["", "EXIT CODES", *[f"  {k}  {v}" for k, v in sorted(info["exit_codes"].items())]]
    if info["common_mistakes"]:
        L += ["", "COMMON MISTAKES", *[f"  - {m}" for m in info["common_mistakes"]]]
    if info.get("subcommands"):
        L += ["", "SUBCOMMANDS", *[f"  {s['name']}  {s['help']}" for s in info["subcommands"]]]
    return L


def exit_code_table() -> list[tuple[int, str]]:
    return [(int(c), EXIT_CODES[int(c)]) for c in ExitCode]
