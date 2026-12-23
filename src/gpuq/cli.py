"""gpuq command line interface (PLAN §13, §13A). Console script: ``gpuq = gpuq.cli:main``.

Design notes
------------
* The CLI talks to the daemon only through ``gpuq.ipc_client``; it never reads stdin.
* ``run(argv) -> int`` does all the work (testable); ``main()`` calls ``sys.exit(run())``.
* ``--help`` / ``-h`` anywhere print ``gpuq help <command>``; the ``--`` split for submit/run is
  done here before Click sees the arguments, so the user command is passed verbatim.
* Results go to stdout, diagnostics to stderr; with ``--json`` (or ``GPUQ_OUTPUT=json``) stdout
  carries JSON only (see ``gpuq.ui.output`` for the conventions).
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import typer
import typer.main

from gpuq import SCHEMA_VERSION, __version__, agent_setup
from gpuq.config import Config, load_config
from gpuq.contracts.errors import ErrorCode, ExitCode, GpuqError
from gpuq.contracts.models import JobState
from gpuq.contracts.units import format_duration, parse_duration, parse_mib
from gpuq.ipc_client import IpcClient, socket_path
from gpuq.ui import help as uhelp
from gpuq.ui import output as o
from gpuq.ui import tables as t
from gpuq.ui.output import ExitWith

try:  # click is vendored inside newer typer releases
    from click import exceptions as cex
except ImportError:  # pragma: no cover
    from typer._click import exceptions as cex  # type: ignore[no-redef]

DEFAULT_RUN_TIMEOUT = "9m"
TERMINAL = t.TERMINAL
INTERRUPTED = 130


# =========================================================================== state


@dataclass
class State:
    json: bool = False
    tail: list[str] = field(default_factory=list)  # user command after `--` (submit/run)
    _config: Config | None = None

    def config(self) -> Config:
        if self._config is None:
            self._config = load_config()
        return self._config

    def client(self, *, autostart: bool = True, **kw: Any) -> IpcClient:
        return IpcClient(self.config(), autostart=autostart, **kw)


def _state(ctx: typer.Context) -> State:
    obj = ctx.obj
    if not isinstance(obj, State):  # e.g. invoked via CliRunner without our run()
        obj = State(json=o.json_requested())
        ctx.obj = obj
    return obj


# =========================================================================== option aliases

JsonOpt = Annotated[
    bool, typer.Option("--json", help="print JSON only on stdout (also: GPUQ_OUTPUT=json)")
]
ProjectOpt = Annotated[
    str | None,
    typer.Option("--project", help="project name (default: git repo name of the current dir)"),
]
TimeoutOpt = Annotated[
    str | None,
    typer.Option(
        "--timeout", help="give up waiting after this long, e.g. 30m, 6h (job keeps running)"
    ),
]

# --- submit/run options (shared)
VramOpt = Annotated[
    str | None,
    typer.Option("--vram", help="peak VRAM per GPU: 40G, 512M, or 'auto' (needs a profile)"),
]
NameOpt = Annotated[
    str | None, typer.Option("--name", help="job name (also the default profile key)")
]
GpusOpt = Annotated[int, typer.Option("--gpus", min=1, help="number of GPUs (--vram is per GPU)")]
MarginOpt = Annotated[
    float | None,
    typer.Option("--margin", min=0.0, help="reservation margin, e.g. 0.15 (0 for vLLM)"),
]
HostOpt = Annotated[str | None, typer.Option("--host", help="pin to a host, e.g. rtx5090")]
AfterOkOpt = Annotated[
    list[str] | None,
    typer.Option("--after-ok", help="run only after these job IDs COMPLETE, e.g. 1001,1002"),
]
UrgentOpt = Annotated[
    bool, typer.Option("--urgent", help="run first (ONLY when the user explicitly asked)")
]
RetryOpt = Annotated[
    bool,
    typer.Option(
        "--retry-on-oom/--no-retry", help="auto-retry once with a larger reservation on OOM"
    ),
]
MaxRetriesOpt = Annotated[
    int | None, typer.Option("--max-oom-retries", min=0, help="max automatic OOM retries")
]
IdemOpt = Annotated[
    str | None, typer.Option("--idempotency-key", help="same key => no duplicate job on re-submit")
]
ProfileKeyOpt = Annotated[
    str | None, typer.Option("--profile-key", help="VRAM profile key (default: --name)")
]

app = typer.Typer(
    name="gpuq",
    help="Shared GPU job queue. Submit GPU jobs here; never run them directly.",
    add_completion=False,
    no_args_is_help=False,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": []},
)
daemon_app = typer.Typer(
    name="daemon",
    help="Manage the gpuq daemon (start | stop | status).",
    add_completion=False,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": []},
)
app.add_typer(daemon_app, name="daemon")


def _group() -> Any:
    return typer.main.get_command(app)


# =========================================================================== helpers


def _git(cwd: str, *args: str) -> str | None:
    try:
        r = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def default_project(cwd: str | None = None) -> str:
    """Git toplevel directory name, falling back to the current directory name."""
    cwd = cwd or os.getcwd()
    top = _git(cwd, "rev-parse", "--show-toplevel")
    return Path(top).name if top else (Path(cwd).name or "default")


def git_info(cwd: str) -> tuple[str | None, bool | None]:
    head = _git(cwd, "rev-parse", "HEAD")
    if head is None:
        return None, None
    dirty = _git(cwd, "status", "--porcelain")
    return head, bool(dirty)


def _usage(msg: str, hint: str, code: ErrorCode = ErrorCode.USAGE) -> GpuqError:
    return GpuqError(code, msg, hint=hint)


def _parse_ids(values: list[str] | None, what: str = "--after-ok") -> list[int]:
    ids: list[int] = []
    for v in values or []:
        for part in re.split(r"[,\s]+", v.strip()):
            if not part:
                continue
            try:
                ids.append(int(part.lstrip("#")))
            except ValueError:
                raise _usage(
                    f"invalid job id {part!r} for {what}",
                    "use numeric job IDs, e.g. --after-ok 1001,1002",
                ) from None
    return ids


def _duration(text: str | None) -> float | None:
    return None if text is None else parse_duration(text)


def _emit(state: State, data: dict[str, Any], lines: list[str]) -> None:
    if state.json:
        o.emit_json(data)
    else:
        for ln in lines:
            o.out(ln)


def _items(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    v = data.get(key)
    if v is None:
        v = data.get("jobs") or data.get("items") or []
    return list(v)


# =========================================================================== root


def _version_cb(ctx: typer.Context, value: bool) -> None:
    if value:
        if _state(ctx).json or o.json_requested():
            o.emit_json({"version": __version__})
        else:
            o.out(f"gpuq {__version__} (schema_version {SCHEMA_VERSION})")
        raise ExitWith(0)


def _json_cb(ctx: typer.Context, value: bool) -> None:
    if value:
        _state(ctx).json = True


@app.callback(invoke_without_command=True)
def _root(
    ctx: typer.Context,
    version: Annotated[
        bool, typer.Option("--version", callback=_version_cb, is_eager=True, help="print version")
    ] = False,
    json_: Annotated[
        bool, typer.Option("--json", callback=_json_cb, help="JSON output for the whole command")
    ] = False,
) -> None:
    """Shared GPU job queue. Submit GPU jobs here; never run them directly."""
    if ctx.invoked_subcommand is None:
        _show_quickstart(_state(ctx))


def _show_quickstart(state: State) -> None:
    if state.json:
        o.emit_json(uhelp.help_schema(_group()))
        return
    status = None
    project = default_project()
    try:
        client = state.client(autostart=False, connect_timeout_s=0.5, read_timeout_s=3.0)
        status = client.request("status", {"project": project})
    except GpuqError as e:
        if e.code == ErrorCode.CONFIG_ERROR:
            o.err(f"note: {e.message}")
    for ln in uhelp.render_quickstart(_group(), status, project):
        o.out(ln)


# =========================================================================== help


@app.command("help")
def help_cmd(
    ctx: typer.Context,
    topic: Annotated[
        str | None,
        typer.Argument(help="a command name (e.g. submit) or 'agents' for the full policy"),
    ] = None,
    json_: JsonOpt = False,
) -> None:
    """Show usage. No topic: agent quickstart. TOPIC: command help, or 'agents' policy."""
    state = _state(ctx)
    group = _group()
    if json_ or state.json:
        o.emit_json(uhelp.help_schema(group))
        return
    if topic is None:
        _show_quickstart(state)
        return
    if topic == "agents":
        o.out(uhelp.AGENTS_POLICY.rstrip("\n"))
        return
    name = topic
    cmd = group.commands.get(name)
    if cmd is None:
        choices = [*group.commands, "agents"]
        near = uhelp.suggest(name, choices)
        hint = f"Did you mean: {', '.join(near)}? " if near else ""
        raise _usage(
            f"no help topic {name!r}",
            hint + "topics: " + ", ".join(sorted(choices)) + "  (try: gpuq help)",
        )
    for ln in uhelp.render_command_help(name, cmd):
        o.out(ln)


# =========================================================================== submit / run


def _build_submit(
    state: State,
    *,
    project: str | None,
    name: str | None,
    gpus: int,
    vram: str | None,
    margin: float | None,
    host: str | None,
    after_ok: list[str] | None,
    urgent: bool,
    retry_on_oom: bool,
    max_oom_retries: int | None,
    idempotency_key: str | None,
    profile_key: str | None,
    dry_run: bool,
) -> dict[str, Any]:
    if not state.tail:
        raise _missing_command("submit")
    if vram is None:
        raise _usage(
            "--vram is required (peak VRAM per GPU)",
            "pass --vram 40G, or --vram auto if a profile exists (gpuq profiles)",
            ErrorCode.INVALID_VRAM,
        )
    cwd = os.getcwd()
    head, dirty = git_info(cwd)
    retry: dict[str, Any] = {"oom_retry": retry_on_oom}
    if max_oom_retries is not None:
        retry["max_oom_retries"] = max_oom_retries
    args: dict[str, Any] = {
        "command": list(state.tail),
        "cwd": cwd,
        "env": dict(os.environ),
        "project": project or default_project(cwd),
        "name": name,
        "gpus": gpus,
        "margin": margin,
        "host": host,
        "after_ok": _parse_ids(after_ok),
        "urgent": urgent,
        "retry": retry,
        "idempotency_key": idempotency_key,
        "profile_key": profile_key,
        "git_head": head,
        "git_dirty": dirty,
        "dry_run": dry_run,
    }
    if vram.strip().lower() == "auto":
        args["vram_auto"] = True
        args["vram_mib"] = None
    else:
        args["vram_auto"] = False
        args["vram_mib"] = parse_mib(vram)
    return args


def _missing_command(cmd: str, stray: list[str] | None = None) -> GpuqError:
    example = {
        "submit": "gpuq submit --vram 40G -- python train.py",
        "run": "gpuq run --vram 4G -- python smoke.py",
    }[cmd]
    if stray:
        example = f"gpuq {cmd} --vram 40G -- {' '.join(stray)}"
    return GpuqError(
        ErrorCode.MISSING_COMMAND,
        "no command to run: put it after `--` (everything after `--` is run verbatim)"
        + (f"; did you forget `--` before {stray[0]!r}?" if stray else ""),
        hint=f"correct example: {example}",
    )


@app.command("submit")
def submit(
    ctx: typer.Context,
    project: ProjectOpt = None,
    name: NameOpt = None,
    gpus: GpusOpt = 1,
    vram: VramOpt = None,
    margin: MarginOpt = None,
    host: HostOpt = None,
    after_ok: AfterOkOpt = None,
    urgent: UrgentOpt = False,
    retry_on_oom: RetryOpt = True,
    max_oom_retries: MaxRetriesOpt = None,
    idempotency_key: IdemOpt = None,
    profile_key: ProfileKeyOpt = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="show reservation and placement; do not submit")
    ] = False,
    json_: JsonOpt = False,
) -> None:
    """Queue a GPU job: `gpuq submit --vram 40G -- COMMAND...` (the `--` is required)."""
    state = _state(ctx)
    args = _build_submit(
        state,
        project=project,
        name=name,
        gpus=gpus,
        vram=vram,
        margin=margin,
        host=host,
        after_ok=after_ok,
        urgent=urgent,
        retry_on_oom=retry_on_oom,
        max_oom_retries=max_oom_retries,
        idempotency_key=idempotency_key,
        profile_key=profile_key,
        dry_run=dry_run,
    )
    data = state.client().request("submit", args)
    _emit(state, data, t.render_submit(data))


class _Follower(threading.Thread):
    """Streams one log stream of a job to a sink until the job ends or ``stop`` is set."""

    def __init__(self, state: State, job_id: int, stream: str, sink: Any) -> None:
        super().__init__(daemon=True)
        self.state, self.job_id, self.stream, self.sink = state, job_id, stream, sink
        self.lines_seen = 0

    def run(self) -> None:
        try:
            s = self.state.client().stream(
                "logs",
                {"job_id": self.job_id, "stream": self.stream, "tail": None, "follow": True},
            )
            for ev in s:
                for ln in ev.get("lines", []):
                    self.sink.write(ln + "\n")
                    self.lines_seen += 1
                self.sink.flush()
        except (GpuqError, OSError, ValueError):
            pass  # wait() is authoritative; log following is best effort


@app.command("run")
def run_cmd(
    ctx: typer.Context,
    project: ProjectOpt = None,
    name: NameOpt = None,
    gpus: GpusOpt = 1,
    vram: VramOpt = None,
    margin: MarginOpt = None,
    host: HostOpt = None,
    after_ok: AfterOkOpt = None,
    urgent: UrgentOpt = False,
    retry_on_oom: RetryOpt = True,
    max_oom_retries: MaxRetriesOpt = None,
    idempotency_key: IdemOpt = None,
    profile_key: ProfileKeyOpt = None,
    timeout: Annotated[
        str,
        typer.Option("--timeout", help="max time to wait; the job keeps running after that"),
    ] = DEFAULT_RUN_TIMEOUT,
    json_: JsonOpt = False,
) -> None:
    """Submit, stream output and wait: for SHORT checks only (< 9m). Exits 0 if COMPLETED else 1."""
    state = _state(ctx)
    timeout_s = parse_duration(timeout)
    args = _build_submit(
        state,
        project=project,
        name=name,
        gpus=gpus,
        vram=vram,
        margin=margin,
        host=host,
        after_ok=after_ok,
        urgent=urgent,
        retry_on_oom=retry_on_oom,
        max_oom_retries=max_oom_retries,
        idempotency_key=idempotency_key,
        profile_key=profile_key,
        dry_run=False,
    )
    client = state.client()
    sub = client.request("submit", args)
    jid = int(sub["job_id"])
    sub_lines = t.render_submit(sub)
    o.err(sub_lines[0])
    o.flush()
    # In JSON mode stdout is reserved for the final JSON: job output goes to stderr.
    out_sink = sys.stderr if state.json else sys.stdout
    followers = [
        _Follower(state, jid, "stdout", out_sink),
        _Follower(state, jid, "stderr", sys.stderr),
    ]
    for f in followers:
        f.start()
    try:
        res = _do_wait(state, [jid], any_=False, timeout_s=timeout_s, progress=False)
    except KeyboardInterrupt:
        o.err(f"interrupted: stopped waiting; job {jid} keeps running (not cancelled)")
        o.err(f"hint: gpuq wait {jid}  (cancel only with: gpuq cancel {jid})")
        raise ExitWith(INTERRUPTED) from None
    for f in followers:
        f.join(timeout=3.0)
    # best effort: streams that delivered nothing (e.g. follow ended early) are fetched once
    for f, sink in zip(followers, (out_sink, sys.stderr), strict=True):
        if f.lines_seen == 0 and not res.get("timed_out"):
            try:
                d = client.request("logs", {"job_id": jid, "stream": f.stream, "tail": None})
                for ln in d.get("lines", []):
                    sink.write(ln + "\n")
            except GpuqError:
                pass
    code = _wait_exit(res, any_=False)
    r = (res.get("results") or [{}])[0]
    if state.json:
        o.emit_json(
            {
                "job_id": jid,
                "state": r.get("state"),
                "exit_code": r.get("exit_code"),
                "timed_out": bool(res.get("timed_out")),
                "summary": r.get("summary"),
                "run_exit_code": code,
                "submit": sub,
            }
        )
    elif res.get("timed_out"):
        o.err(
            f"run timed out after {format_duration(timeout_s)}: job {jid} is still "
            f"{r.get('state', 'running')} and keeps running (not cancelled)"
        )
        o.err(f"hint: gpuq wait {jid}   (cancel with: gpuq cancel {jid})")
    else:
        o.err(r.get("summary") or f"job {jid} {r.get('state')}")
        if code != 0:
            o.err(f"hint: gpuq show {jid}   (stderr tail and OOM info)")
    raise ExitWith(code)


# =========================================================================== wait

WAIT_RECONNECTS = 3  # consecutive lost connections tolerated by `gpuq wait` (daemon restart)


def _do_wait(
    state: State, ids: list[int], *, any_: bool, timeout_s: float | None, progress: bool
) -> dict[str, Any]:
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    reconnects = 0
    left = timeout_s
    while True:
        args: dict[str, Any] = {"job_ids": ids, "any": any_, "timeout_s": left}
        # Opening the stream auto-starts the daemon; a failure here is final.
        stream = state.client().stream(
            "wait", args, timeout_s=None if left is None else left + 30.0
        )
        try:
            for ev in stream:
                reconnects = 0
                if not progress:
                    continue
                if state.json:
                    o.emit_ndjson({"event": "state", **ev})
                else:
                    o.err(f"job {ev.get('job_id')}: {ev.get('state')}")
                    o.flush()
            return stream.data or {"results": [], "timed_out": False}
        except GpuqError as e:
            # The daemon went away mid-wait (restart/upgrade): jobs keep running, so wait
            # again instead of failing the caller (an agent would read this as a lost job).
            if e.code != ErrorCode.DAEMON_UNAVAILABLE or reconnects >= WAIT_RECONNECTS:
                raise
            reconnects += 1
            if not state.json:
                o.err("daemon connection lost; reconnecting (jobs keep running)")
                o.flush()
            time.sleep(1.0)
            left = None if deadline is None else max(0.0, deadline - time.monotonic())


def _wait_exit(res: dict[str, Any], *, any_: bool) -> int:
    if res.get("timed_out"):
        return int(ExitCode.TIMEOUT)
    results = res.get("results") or []
    if any_:
        results = [r for r in results if r.get("state") in TERMINAL]
    ok = bool(results) and all(r.get("state") == "COMPLETED" for r in results)
    return int(ExitCode.OK if ok else ExitCode.JOB_FAILED)


@app.command("wait")
def wait(
    ctx: typer.Context,
    job_ids: Annotated[list[int], typer.Argument(help="job ID(s), space separated")],
    any_: Annotated[
        bool, typer.Option("--any", help="return when the FIRST job finishes (default: all)")
    ] = False,
    timeout: TimeoutOpt = None,
    progress: Annotated[
        bool,
        typer.Option("--progress", help="also print state changes (stderr; NDJSON with --json)"),
    ] = False,
    json_: JsonOpt = False,
) -> None:
    """Block until job(s) finish. Exit 0 COMPLETED, 1 failed/oom/cancelled, 2 timeout.
    Run it in the background; do not poll."""
    state = _state(ctx)
    timeout_s = _duration(timeout)
    try:
        res = _do_wait(state, list(job_ids), any_=any_, timeout_s=timeout_s, progress=progress)
    except KeyboardInterrupt:
        o.err(f"interrupted: stopped waiting; jobs {','.join(map(str, job_ids))} keep running")
        o.err(f"hint: gpuq wait {' '.join(map(str, job_ids))}")
        raise ExitWith(INTERRUPTED) from None
    code = _wait_exit(res, any_=any_)
    if state.json:
        o.emit_json({**res, "exit_code": code})
    else:
        results = res.get("results") or []
        pending = [r for r in results if r.get("state") not in TERMINAL]
        if res.get("timed_out"):
            waited = f" after {format_duration(timeout_s)}" if timeout_s else ""
            o.out(
                f"timeout{waited}: {len(pending)} of {len(results)} job(s) still running "
                "(not cancelled)"
            )
        elif len(results) > 1:
            counts: dict[str, int] = {}
            for r in results:
                counts[r.get("state", "?")] = counts.get(r.get("state", "?"), 0) + 1
            o.out(
                f"{len(results)} jobs: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
            )
        for r in results:
            if r.get("state") in TERMINAL or not res.get("timed_out"):
                o.out(r.get("summary") or f"job {r.get('job_id')} {r.get('state')}")
            else:
                o.out(f"job {r.get('job_id')} {r.get('state')} (still running)")
        if res.get("timed_out") and pending:
            o.out("next: gpuq wait " + " ".join(str(r["job_id"]) for r in pending))
        elif code == int(ExitCode.JOB_FAILED):
            bad = next((r for r in results if r.get("state") != "COMPLETED"), None)
            if bad:
                o.out(f"next: gpuq show {bad['job_id']}   (stderr tail, OOM info)")
    raise ExitWith(code)


# =========================================================================== status & lists


@app.command("status")
def status(
    ctx: typer.Context,
    project: ProjectOpt = None,
    watch: Annotated[
        bool, typer.Option("--watch", help="live view (TTY) / NDJSON snapshots with --json")
    ] = False,
    interval: Annotated[float, typer.Option("--interval", min=0.2, help="refresh seconds")] = 2.0,
    json_: JsonOpt = False,
) -> None:
    """GPU and queue overview: per-GPU used/reserved/effective free, drains, job counts."""
    state = _state(ctx)
    client = state.client()
    focus = project or default_project()

    def poll() -> dict[str, Any]:
        return client.request("status", {"project": focus})

    if watch and state.json:
        try:
            while True:
                o.emit_ndjson(poll())
                time.sleep(interval)
        except KeyboardInterrupt:
            return
    if watch and o.is_tty():
        from gpuq.ui import dashboard

        dashboard.watch(poll, interval)
        return
    if watch:
        raise _usage(
            "--watch needs a terminal for the live view",
            "use `gpuq status --watch --json` for an NDJSON stream, or plain `gpuq status`",
        )
    data = poll()
    _emit(state, data, t.render_status(data, project=focus))


@app.command("queue")
def queue(ctx: typer.Context, project: ProjectOpt = None, json_: JsonOpt = False) -> None:
    """List waiting jobs (PENDING / BLOCKED), oldest first."""
    state = _state(ctx)
    data = state.client().request("queue", {"project": project} if project else {})
    jobs = _items(data, "jobs")
    scope = f" for project '{project}'" if project else ""
    _emit(state, data, t.render_jobs(jobs, empty=f"no pending jobs{scope}"))


def _states(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    valid = [s.value for s in JobState]
    out: list[str] = []
    for v in values:
        for part in re.split(r"[,\s]+", v.strip()):
            if not part:
                continue
            up = part.upper()
            if up not in valid:
                near = uhelp.suggest(up, valid)
                raise _usage(
                    f"unknown state {part!r}",
                    (f"Did you mean {near[0]}? " if near else "") + "states: " + ", ".join(valid),
                )
            out.append(up)
    return out


LimitOpt = Annotated[int, typer.Option("--limit", "-n", min=1, help="max rows to show")]


@app.command("jobs")
def jobs(
    ctx: typer.Context,
    project: ProjectOpt = None,
    state_: Annotated[
        list[str] | None,
        typer.Option("--state", help="filter by state, e.g. RUNNING or RUNNING,PENDING"),
    ] = None,
    limit: LimitOpt = 50,
    json_: JsonOpt = False,
) -> None:
    """List jobs (all projects unless --project)."""
    state = _state(ctx)
    args: dict[str, Any] = {"limit": limit}
    if project:
        args["project"] = project
    states = _states(state_)
    if states:
        args["states"] = states
    data = state.client().request("jobs", args)
    rows = _items(data, "jobs")
    what = " ".join([*(s.lower() for s in states or []), "jobs"])
    scope = f" for project '{project}'" if project else ""
    _emit(
        state,
        data,
        t.render_jobs(
            rows,
            empty=f"no {what}{scope}",
            total=data.get("total"),
            more_hint=f"gpuq jobs --limit {limit * 10}",
        ),
    )


@app.command("history")
def history(
    ctx: typer.Context,
    project: ProjectOpt = None,
    since: Annotated[
        str | None, typer.Option("--since", help="only jobs finished within this long, e.g. 24h")
    ] = None,
    limit: LimitOpt = 50,
    json_: JsonOpt = False,
) -> None:
    """Finished jobs (newest first)."""
    state = _state(ctx)
    args: dict[str, Any] = {"limit": limit}
    if project:
        args["project"] = project
    if since:
        args["since_s"] = parse_duration(since)
    data = state.client().request("history", args)
    rows = _items(data, "jobs")
    scope = f" for project '{project}'" if project else ""
    _emit(
        state,
        data,
        t.render_jobs(
            rows,
            empty=f"no finished jobs{scope}" + (f" in the last {since}" if since else ""),
            total=data.get("total"),
            more_hint=f"gpuq history --limit {limit * 10}",
        ),
    )


@app.command("profiles")
def profiles(ctx: typer.Context, project: ProjectOpt = None, json_: JsonOpt = False) -> None:
    """VRAM profiles (peak per project/profile key) used by --vram auto."""
    state = _state(ctx)
    data = state.client().request("profiles", {"project": project} if project else {})
    rows = _items(data, "profiles")
    scope = f" for project '{project}'" if project else ""
    _emit(
        state,
        data,
        t.render_profiles(rows, empty=f"no profiles{scope}: run a job with --vram first"),
    )


# =========================================================================== per-job commands


@app.command("show")
def show(
    ctx: typer.Context,
    job_id: Annotated[int, typer.Argument(help="job ID")],
    full: Annotated[bool, typer.Option("--full", help="all fields, env and event history")] = False,
    json_: JsonOpt = False,
) -> None:
    """Job details; failed jobs include stderr tail and OOM evidence."""
    state = _state(ctx)
    data = state.client().request("show", {"job_id": job_id, "full": full})
    _emit(state, data, t.render_show(data, full=full))


@app.command("logs")
def logs(
    ctx: typer.Context,
    job_id: Annotated[int, typer.Argument(help="job ID")],
    tail: Annotated[int, typer.Option("--tail", "-n", min=0, help="last N lines (0 = all)")] = 50,
    grep: Annotated[
        str | None, typer.Option("--grep", help="only lines matching this regex")
    ] = None,
    stderr: Annotated[bool, typer.Option("--stderr", help="show stderr instead of stdout")] = False,
    raw: Annotated[
        bool, typer.Option("--raw", help="original output (no tqdm/long-line cleanup)")
    ] = False,
    follow: Annotated[
        bool, typer.Option("--follow", "-f", help="stream until the job ends")
    ] = False,
    json_: JsonOpt = False,
) -> None:
    """Job output: last 50 lines by default."""
    state = _state(ctx)
    stream_name = "stderr" if stderr else "stdout"
    args: dict[str, Any] = {
        "job_id": job_id,
        "stream": stream_name,
        "tail": tail or None,
        "grep": grep,
        "raw": raw,
        "follow": follow,
    }
    client = state.client()
    if follow:
        s = client.stream("logs", args)
        seen = False
        try:
            for ev in s:
                seen = True
                if state.json:
                    o.emit_ndjson(ev)
                else:
                    for ln in ev.get("lines", []):
                        o.out(ln)
                    o.flush()
        except KeyboardInterrupt:
            return  # following was the point; Ctrl-C is the normal way out
        final = s.data or {}
        if not seen and final.get("lines"):
            _emit(state, final, list(final["lines"]))
        return
    data = client.request("logs", args)
    _emit(state, data, t.render_logs(data, tail=tail or None))


@app.command("cancel")
def cancel(
    ctx: typer.Context,
    job_ids: Annotated[list[int] | None, typer.Argument(help="job ID(s) to cancel")] = None,
    project: ProjectOpt = None,
    all_: Annotated[
        bool, typer.Option("--all", help="with --project P: cancel every unfinished job of P")
    ] = False,
    json_: JsonOpt = False,
) -> None:
    """Cancel job(s). Safe to repeat. Bulk cancel needs an explicit scope: --project P --all."""
    state = _state(ctx)
    client = state.client()
    if all_:
        if not project or job_ids:
            raise _usage(
                "--all needs --project P (and no job IDs)",
                "e.g. gpuq cancel --project my-repo --all",
            )
        reqs = [{"job_id": None, "project": project, "all": True}]
    elif job_ids:
        reqs = [{"job_id": i} for i in job_ids]
    else:
        raise _usage(
            "cancel needs a job ID",
            "gpuq cancel 1001   or   gpuq cancel --project my-repo --all",
        )
    cancelled: list[int] = []
    finished: list[int] = []
    for r in reqs:
        d = client.request("cancel", r)
        cancelled += d.get("cancelled", [])
        finished += d.get("already_finished", [])
    data = {"cancelled": cancelled, "already_finished": finished}
    lines = []
    if cancelled:
        lines.append("cancelled: " + ", ".join(map(str, cancelled)))
    if finished:
        lines.append("already finished (nothing to do): " + ", ".join(map(str, finished)))
    if not lines:
        lines.append("nothing to cancel: no unfinished matching jobs")
    _emit(state, data, lines)


@app.command("retry")
def retry(
    ctx: typer.Context,
    job_id: Annotated[int, typer.Argument(help="finished job ID to re-queue")],
    vram: Annotated[
        str | None, typer.Option("--vram", help="new peak VRAM per GPU, e.g. 56G")
    ] = None,
    json_: JsonOpt = False,
) -> None:
    """Re-queue a FAILED/OOM/CANCELLED job, optionally with a new --vram."""
    state = _state(ctx)
    args: dict[str, Any] = {"job_id": job_id, "vram_mib": parse_mib(vram) if vram else None}
    data = state.client().request("retry", args)
    jid = data.get("job_id", job_id)
    lines = [f"job {jid} re-queued: {data.get('state', 'PENDING')}"]
    if data.get("reserved_vram_mib"):
        lines.append(f"vram: reserved {o.gib(data['reserved_vram_mib'])} per GPU")
    lines.append(f"next: gpuq wait {jid}")
    _emit(state, data, lines)


@app.command("urgent")
def urgent(
    ctx: typer.Context,
    job_id: Annotated[int, typer.Argument(help="pending job ID")],
    json_: JsonOpt = False,
) -> None:
    """Mark a pending job urgent (ONLY when the user explicitly asked for it to run first)."""
    state = _state(ctx)
    data = state.client().request("urgent", {"job_id": job_id})
    _emit(
        state,
        data,
        [
            f"job {data.get('job_id', job_id)} marked urgent: {data.get('state')}",
            f"next: gpuq wait {job_id}",
        ],
    )


@app.command("explain")
def explain(
    ctx: typer.Context,
    job_id: Annotated[int, typer.Argument(help="PENDING/BLOCKED job ID")],
    json_: JsonOpt = False,
) -> None:
    """Why a job is not running yet, per GPU, with the shortfall."""
    state = _state(ctx)
    data = state.client().request("explain", {"job_id": job_id})
    _emit(state, data, t.render_explain(data))


# =========================================================================== doctor


def _local_checks(state: State) -> tuple[list[dict[str, Any]], Config | None]:
    checks: list[dict[str, Any]] = []
    cfg: Config | None = None
    try:
        cfg = state.config()
        src = cfg.source_path or "built-in defaults (no config file)"
        checks.append({"name": "config", "level": "ok", "message": f"loaded from {src}"})
        if not cfg.hosts:
            checks.append(
                {
                    "name": "hosts",
                    "level": "error",
                    "message": "no hosts configured: gpuq has no built-in GPUs, nothing can run",
                    "hint": "copy configs/example.yaml to ~/.config/gpuq/config.yaml and list "
                    "the GPU indices gpuq may use",
                }
            )
    except GpuqError as e:
        checks.append(
            {
                "name": "config",
                "level": "error",
                "message": e.message,
                "hint": e.hint or "fix the config file",
            }
        )
        return checks, None
    sock = socket_path(cfg)
    if os.path.exists(sock):
        checks.append({"name": "socket", "level": "ok", "message": f"{sock} exists"})
    else:
        checks.append(
            {
                "name": "socket",
                "level": "warn",
                "message": f"{sock} does not exist (daemon not running)",
                "hint": "start it with: gpuq daemon start",
            }
        )
    checks += _scope_checks()
    root = agent_setup.project_root()
    checks += agent_setup.check(root)
    return checks, cfg


def _scope_checks() -> list[dict[str, Any]]:
    from gpuq import userunit

    ok, reason = userunit.support()
    if not ok:
        return [
            {
                "name": "daemon_service",
                "level": "warn",
                "message": f"no systemd user service ({reason}): an auto-started daemon may stop "
                "when the terminal/agent session that started it ends",
                "hint": "start the daemon from a long-lived shell (tmux/screen) or enable "
                "a systemd user manager",
            }
        ]
    out = [
        {
            "name": "daemon_service",
            "level": "ok",
            "message": "daemon starts as a transient systemd user service "
            "(survives the session that started it)",
        }
    ]
    if userunit.linger_enabled() is False:
        out.append(
            {
                "name": "linger",
                "level": "warn",
                "message": "systemd linger is off: the daemon and running jobs stop when you "
                "log out of every session",
                "hint": "loginctl enable-linger",
            }
        )
    return out


@app.command("doctor")
def doctor(ctx: typer.Context, json_: JsonOpt = False) -> None:
    """Check daemon, GPUs, hosts and the project's CLAUDE.md/AGENTS.md gpuq block."""
    state = _state(ctx)
    checks, cfg = _local_checks(state)
    daemon_down = False
    if cfg is not None:
        try:
            d = state.client(autostart=False, connect_timeout_s=1.0).request("doctor", {})
            checks += d.get("checks", [])
        except GpuqError as e:
            daemon_down = e.code == ErrorCode.DAEMON_UNAVAILABLE
            checks.append(
                {
                    "name": "daemon",
                    "level": "error",
                    "message": e.message,
                    "hint": e.hint or "start it with: gpuq daemon start",
                }
            )
    errors = [c for c in checks if c.get("level") == "error"]
    _emit(state, {"checks": checks, "ok": not errors}, t.render_doctor(checks))
    if daemon_down:
        raise ExitWith(ExitCode.UNAVAILABLE)
    if errors:
        raise ExitWith(ExitCode.JOB_FAILED)


# =========================================================================== daemon


@daemon_app.command("start")
def daemon_start(ctx: typer.Context, json_: JsonOpt = False) -> None:
    """Start the daemon in the background (no-op if it is already running)."""
    state = _state(ctx)
    client = state.client(autostart=False)
    was_up = client.is_up()
    if not was_up:
        try:
            import gpuq.daemon as daemon

            ok = bool(daemon.ensure_running(state.config(), 10.0))
        except Exception as e:  # noqa: BLE001 - NotImplementedError etc.
            raise GpuqError(
                ErrorCode.DAEMON_UNAVAILABLE,
                f"could not start the daemon: {e or type(e).__name__}",
                hint=f"check the log: {state.config().path(state.config().storage.daemon_log)}",
            ) from e
        if not ok:
            raise GpuqError(
                ErrorCode.DAEMON_UNAVAILABLE,
                "the daemon did not come up in time",
                hint=f"check the log: {state.config().path(state.config().storage.daemon_log)}",
            )
    data = client.request("daemon_status", {})
    lines = [
        "daemon already running" if was_up else "daemon started",
        *t.render_daemon_info(data)[1:],
    ]
    _emit(state, {**data, "started": not was_up}, lines)


@daemon_app.command("stop")
def daemon_stop(ctx: typer.Context, json_: JsonOpt = False) -> None:
    """Stop the daemon (running jobs keep running)."""
    state = _state(ctx)
    client = state.client(autostart=False)
    if not client.is_up():
        _emit(state, {"stopped": False, "running": False}, ["daemon was not running"])
        return
    try:
        import gpuq.daemon as daemon

        stopped = bool(daemon.stop(state.config()))
    except NotImplementedError:
        client.request("daemon_stop", {})
        stopped = True
    _emit(
        state,
        {"stopped": stopped},
        ["daemon stopped (running jobs keep running)"]
        if stopped
        else ["daemon did not stop in time"],
    )
    if not stopped:
        raise ExitWith(ExitCode.UNAVAILABLE)


@daemon_app.command("status")
def daemon_status(ctx: typer.Context, json_: JsonOpt = False) -> None:
    """Is the daemon running? (never starts it)"""
    state = _state(ctx)
    try:
        data = state.client(autostart=False, connect_timeout_s=1.0).request("daemon_status", {})
    except GpuqError as e:
        if e.code != ErrorCode.DAEMON_UNAVAILABLE:
            raise
        if state.json:
            o.emit_json({"running": False, "socket": socket_path(state.config())})
        else:
            o.out("daemon: not running")
            o.err(f"hint: {e.hint}")
        raise ExitWith(ExitCode.UNAVAILABLE) from None
    _emit(state, {"running": True, **data}, t.render_daemon_info(data))


# =========================================================================== remote-install


@app.command("remote-install")
def remote_install(
    ctx: typer.Context,
    host: Annotated[str, typer.Argument(help="ssh host name from the config, or any ssh target")],
    remote_dir: Annotated[
        str | None,
        typer.Option("--dir", help="install dir relative to the remote $HOME"),
    ] = None,
    json_: JsonOpt = False,
) -> None:
    """Install or upgrade the gpuq agent on an SSH host (needs python3 there, nothing else)."""
    from gpuq import remote_install as ri

    state = _state(ctx)
    target, rdir = host, remote_dir
    try:
        h = state.config().hosts.get(host)
    except GpuqError:
        h = None
    if h is not None and h.type == "ssh":
        target = h.hostname or host
        rdir = rdir or ri.remote_dir_from_agent_path(h.agent_path)
    rdir = rdir or ri.DEFAULT_REMOTE_DIR
    try:
        version = ri.install(target, rdir, log=(lambda m: None) if state.json else o.out)
    except RuntimeError as e:
        raise GpuqError(
            ErrorCode.HOST_UNREACHABLE,
            str(e),
            hint=f"check: ssh -o BatchMode=yes {target} true",
        ) from None
    try:
        agent_version = json.loads(version).get("agent_version", version)
    except (ValueError, AttributeError):
        agent_version = version
    data = {"host": host, "target": target, "dir": rdir, "agent_version": agent_version}
    _emit(state, data, [f"installed on {target}:~/{rdir} (agent {agent_version})"])


# =========================================================================== agent-setup


@app.command("agent-setup")
def agent_setup_cmd(
    ctx: typer.Context,
    claude: Annotated[bool, typer.Option("--claude", help="only CLAUDE.md")] = False,
    agents: Annotated[bool, typer.Option("--agents", help="only AGENTS.md")] = False,
    json_: JsonOpt = False,
) -> None:
    """Add/update the gpuq block in this project's CLAUDE.md / AGENTS.md (idempotent)."""
    state = _state(ctx)
    root = agent_setup.project_root()
    results = agent_setup.setup(root, claude=claude, agents=agents)
    data = {
        "root": str(root),
        "block_version": agent_setup.BLOCK_VERSION,
        "files": [r.to_dict() for r in results],
    }
    changed = [r for r in results if r.action != "unchanged"]
    first = (
        f"gpuq block {', '.join(f'{r.action} in {Path(r.path).name}' for r in changed)}"
        if changed
        else "gpuq block already up to date: " + ", ".join(Path(r.path).name for r in results)
    )
    lines = [first, f"root: {root}", "next: commit the file(s); agents read them automatically"]
    _emit(state, data, lines)


# =========================================================================== entry point

_UNKNOWN_CMD = re.compile(r"No such command '([^']*)'")


def _usage_error(e: Any, state: State, argv: list[str]) -> GpuqError:
    msg = str(e.format_message() if hasattr(e, "format_message") else e)
    ctx = getattr(e, "ctx", None)
    cmd_path = ctx.command_path.split()[1:] if ctx is not None else []
    helpcmd = f"gpuq help {cmd_path[0]}" if cmd_path else "gpuq help"
    hint = f"see: {helpcmd}"
    if ctx is not None and cmd_path:
        try:
            hint = f"usage: {uhelp.usage_line(' '.join(cmd_path), ctx.command)}  (see: {helpcmd})"
        except Exception:
            pass
    m = _UNKNOWN_CMD.search(msg)
    if m and ctx is not None:
        names = ctx.command.list_commands(ctx) if hasattr(ctx.command, "list_commands") else []
        near = uhelp.suggest(m.group(1), names)
        hint = (f"Did you mean: {', '.join(near)}? " if near else "") + "commands: gpuq help"
        msg = f"unknown command {m.group(1)!r}"
    elif isinstance(e, cex.NoSuchOption) and ctx is not None:
        opts = sorted(
            {
                n
                for p in ctx.command.params
                for n in [*getattr(p, "opts", []), *getattr(p, "secondary_opts", [])]
            }
        )
        near = uhelp.suggest(e.option_name, opts)
        hint = (f"Did you mean {' or '.join(near)}? " if near else "") + f"see: {helpcmd}"
        msg = f"no such option {e.option_name!r}"
    return GpuqError(ErrorCode.USAGE, msg.rstrip("."), hint=hint)


def _split(argv: list[str], group: Any) -> tuple[list[str], list[str], str | None, bool]:
    """-> (head args, user command tail, command name, saw `--`)."""
    cmd_i = next((i for i, a in enumerate(argv) if not a.startswith("-")), None)
    cmd = argv[cmd_i] if cmd_i is not None else None
    if cmd in ("submit", "run") and "--" in argv[cmd_i:]:
        i = argv.index("--", cmd_i)
        return argv[:i], argv[i + 1 :], cmd, True
    return argv, [], cmd, False


def _stray(group: Any, cmd: str, args: list[str]) -> list[str]:
    """Tokens from the first positional (unwrapped command) on, when `--` was forgotten."""
    command = group.commands[cmd]
    flags = {
        n: bool(getattr(p, "is_flag", False))
        for p in command.params
        for n in [*getattr(p, "opts", []), *getattr(p, "secondary_opts", [])]
    }
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("-"):
            if "=" not in a and not flags.get(a, True) and i + 1 < len(args):
                i += 1
            i += 1
            continue
        return args[i:]
    return []


def run(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    group = _group()
    head, tail, cmd, has_sep = _split(argv, group)
    state = State(json=o.json_requested("--json" in head), tail=tail)
    try:
        wants_help = any(a in ("--help", "-h") for a in head)
        if wants_help:
            sub = [a for a in head if not a.startswith("-")]
            if sub:
                head = ["help", sub[0]]
            else:
                head = ["help"]
        elif cmd in ("submit", "run") and not tail:
            cmd_i = head.index(cmd)
            stray = [] if has_sep else _stray(group, cmd, head[cmd_i + 1 :])
            raise _missing_command(cmd, stray)
        rc = app(args=head, prog_name="gpuq", obj=state, standalone_mode=False)
        # typer turns a KeyboardInterrupt into Exit(130) and, with standalone_mode=False,
        # returns that code instead of raising it
        if isinstance(rc, int) and rc != 0:
            if rc == INTERRUPTED:
                o.err("interrupted")
            return rc
        return 0
    except ExitWith as e:
        return e.code
    except GpuqError as e:
        return o.render_error(e, as_json=state.json)
    except typer.Abort:
        o.err("interrupted")
        return INTERRUPTED
    except cex.UsageError as e:
        return o.render_error(_usage_error(e, state, argv), as_json=state.json)
    except KeyboardInterrupt:
        o.err("interrupted")
        return INTERRUPTED
    except BrokenPipeError:
        try:
            sys.stdout = open(os.devnull, "w")  # noqa: SIM115
        except OSError:
            pass
        return 0
    except Exception as e:  # noqa: BLE001
        if os.environ.get("GPUQ_DEBUG"):
            raise
        return o.render_error(
            GpuqError(
                ErrorCode.INTERNAL,
                f"unexpected error: {type(e).__name__}: {e}",
                hint="re-run with GPUQ_DEBUG=1 for a traceback; check: gpuq doctor",
            ),
            as_json=state.json,
        )
    finally:
        o.flush()


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
