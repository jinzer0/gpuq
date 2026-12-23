"""Plain-text renderers: fixed-column tables and ``key: value`` blocks (PLAN §13A.1b).

Every renderer returns a list of lines; the first line is the conclusion. No boxes, no color.
Data shapes follow ``gpuq.contracts.ipc``; list commands are assumed to return
``{"jobs": [JobSummary...], "total": int?}`` / ``{"profiles": [ProfileRow...]}``.
"""

# ruff: noqa: E501 - user-facing text lines are kept on one line each

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from gpuq.contracts.units import format_duration, format_mib
from gpuq.ui.output import truncate, with_abs

TERMINAL = {"COMPLETED", "FAILED", "OOM", "CANCELLED", "DEPENDENCY_FAILED"}
WAITING = {"PENDING", "BLOCKED"}


def table(
    headers: Sequence[str], rows: Sequence[Sequence[Any]], *, right: Sequence[int] = ()
) -> list[str]:
    """Fixed-column table; columns separated by two spaces, no trailing whitespace."""
    cells = [[str(c) for c in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in cells:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))

    def fmt(r: Sequence[str]) -> str:
        parts = []
        for i, c in enumerate(r):
            parts.append(c.rjust(widths[i]) if i in right else c.ljust(widths[i]))
        return "  ".join(parts).rstrip()

    return [fmt(headers), *(fmt(r) for r in cells)]


def kv(pairs: Sequence[tuple[str, Any]]) -> list[str]:
    pairs = [(k, v) for k, v in pairs if v is not None and v != ""]
    if not pairs:
        return []
    w = max(len(k) for k, _ in pairs)
    return [f"{k + ':':<{w + 1}} {v}" for k, v in pairs]


# --------------------------------------------------------------------------- submit


def render_submit(d: dict[str, Any]) -> list[str]:
    jid = d.get("job_id")
    state = d.get("state", "?")
    gpus = d.get("assigned_gpus") or []
    reserved = d.get("reserved_vram_mib")
    est = d.get("estimated_peak_vram_mib")
    n = d.get("gpus", 1)
    vram = []
    if reserved is not None:
        vram.append(f"reserved {format_mib(reserved)} per GPU x{n}")
    if est is not None:
        vram.append(f"declared/estimated peak {format_mib(est)}")
    if d.get("dry_run"):
        cands = d.get("candidate_gpus") or []
        if d.get("started") or cands:
            where = ", ".join(cands or gpus) or "a free GPU"
            first = f"dry-run: would start now on {where} (nothing submitted)"
        else:
            reason = d.get("queued_reason") or "no GPU has enough free VRAM right now"
            first = f"dry-run: would queue: {reason} (nothing submitted)"
        lines = [first]
        if vram:
            lines.append("vram: " + ", ".join(vram))
        lines.append("next: remove --dry-run to submit")
        return lines
    if d.get("duplicate"):
        first = f"job {jid} already submitted (idempotency key matched): {state}"
    elif d.get("started") or state in {"RESERVED", "STARTING", "RUNNING"}:
        on = f" on {', '.join(gpus)}" if gpus else ""
        first = f"job {jid} submitted: {state}{on}"
    else:
        reason = d.get("queued_reason") or "waiting for resources"
        first = f"job {jid} queued: {reason}"
    lines = [first]
    lines += kv([("project", d.get("project")), ("name", d.get("name"))])
    if vram:
        lines.append("vram: " + ", ".join(vram))
    if first.split(": ", 1)[0].endswith("queued"):
        lines.append(f"next: gpuq wait {jid}   (why pending: gpuq explain {jid})")
    else:
        lines.append(f"next: gpuq wait {jid}   (output: gpuq logs {jid} --tail 50)")
    return lines


# --------------------------------------------------------------------------- jobs


def _time_cell(j: dict[str, Any]) -> str:
    st = j.get("state")
    if st in WAITING:
        return f"wait {format_duration(j.get('waiting_s'))}"
    return format_duration(j.get("runtime_s"))


def render_jobs(
    jobs: Sequence[dict[str, Any]], *, empty: str, total: int | None = None, more_hint: str = ""
) -> list[str]:
    if not jobs:
        return [empty]
    shown = len(jobs)
    head = f"{shown} job(s)" if not total or total <= shown else f"{shown} of {total} job(s)"
    states: dict[str, int] = {}
    for j in jobs:
        states[j.get("state", "?")] = states.get(j.get("state", "?"), 0) + 1
    head += ": " + ", ".join(f"{n} {s}" for s, n in sorted(states.items()))
    rows = []
    for j in jobs:
        gpus = ",".join(j.get("assigned_gpus") or []) or "-"
        flags = j.get("flags") or []
        state = j.get("state", "?") + ("*" if flags else "")
        rows.append(
            [
                j.get("job_id"),
                state,
                j.get("project", "-"),
                j.get("name") or "-",
                gpus,
                format_mib(j.get("reserved_mib_per_gpu") or j.get("vram_mib")),
                _time_cell(j),
                truncate(j.get("command", ""), 40),
            ]
        )
    lines = [
        head,
        *table(
            ["ID", "STATE", "PROJECT", "NAME", "GPUS", "VRAM", "TIME", "COMMAND"], rows, right=[0]
        ),
    ]
    if any(j.get("flags") for j in jobs):
        lines.append("* = flagged (state_uncertain / host_unreachable / urgent): gpuq show <ID>")
    if total and total > shown:
        lines.append(f"... {total - shown:,} more ({more_hint})")
    return lines


# --------------------------------------------------------------------------- show


def summary_line(j: dict[str, Any]) -> str:
    jid, st = j.get("job_id"), j.get("state", "?")
    if st == "COMPLETED":
        s = f"job {jid} COMPLETED in {format_duration(j.get('runtime_s'))}"
        pvd = j.get("peak_vs_declared") or {}
        if pvd.get("peak_mib") is not None:
            ratio = pvd.get("ratio")
            pct = f" ({ratio * 100:.0f}%)" if ratio is not None else ""
            s += f", peak {format_mib(pvd['peak_mib'])} / declared {format_mib(pvd.get('declared_mib'))}{pct}"
        return s
    if st in {"FAILED", "OOM"}:
        code = j.get("exit_code")
        s = f"job {jid} {st}" + (f" (exit code {code})" if code is not None else "")
        s += f" after {format_duration(j.get('runtime_s'))}"
        if j.get("failure_reason"):
            s += f": {j['failure_reason']}"
        return s
    if st in {"CANCELLED", "DEPENDENCY_FAILED"}:
        return f"job {jid} {st}" + (f": {j['failure_reason']}" if j.get("failure_reason") else "")
    if st in WAITING:
        return f"job {jid} {st} for {format_duration(j.get('waiting_s'))} (why: gpuq explain {jid})"
    gpus = ", ".join(j.get("assigned_gpus") or [])
    s = f"job {jid} {st}" + (f" on {gpus}" if gpus else "")
    return s + f" for {format_duration(j.get('runtime_s'))}"


def render_show(j: dict[str, Any], *, full: bool) -> list[str]:
    lines = [summary_line(j)]
    flags = j.get("flags") or []
    if flags:
        lines.append("flags: " + ", ".join(flags))
    lines += kv(
        [
            ("project", j.get("project")),
            ("name", j.get("name")),
            (
                "gpus",
                ", ".join(j.get("assigned_gpus") or []) or f"{j.get('gpus', 1)} (not assigned)",
            ),
            (
                "reserved",
                f"{format_mib(j.get('reserved_mib_per_gpu'))} per GPU"
                if j.get("reserved_mib_per_gpu")
                else None,
            ),
            ("declared", format_mib(j.get("vram_mib")) if j.get("vram_mib") else None),
            (
                "current/peak",
                f"{format_mib(j.get('current_mib'))} / {format_mib(j.get('peak_mib'))}"
                if j.get("peak_mib") is not None
                else None,
            ),
            ("submitted", with_abs(j.get("submitted_at"))),
            ("started", with_abs(j.get("started_at")) if j.get("started_at") else None),
            ("finished", with_abs(j.get("finished_at")) if j.get("finished_at") else None),
            ("exit code", j.get("exit_code")),
            ("retries", j.get("retry_count") or None),
            ("command", j.get("command")),
        ]
    )
    oom = j.get("oom") or {}
    if oom.get("detected"):
        needed = oom.get("needed_mib")
        lines.append(
            f"oom: observed peak {format_mib(oom.get('observed_peak_mib'))} (lower bound), "
            + (f"needs >= {format_mib(needed)} (from the error), " if needed else "")
            + f"reserved {format_mib(oom.get('reserved_mib'))}, auto-retried: "
            f"{'yes' if oom.get('auto_retried') else 'no'}, retries left: {oom.get('retries_left', 0)}"
        )
        for ln in oom.get("excerpt") or []:
            lines.append(f"  | {truncate(ln, 200)}")
        if oom.get("note"):
            lines.append(f"note: {oom['note']}")
        if oom.get("suggested_retry"):
            lines.append(f"next: {oom['suggested_retry']}   (only if the peak justifies it)")
    if j.get("stderr_tail"):
        lines.append("stderr (last lines):")
        lines += [f"  | {truncate(ln, 200)}" for ln in j["stderr_tail"]]
    pvd = j.get("peak_vs_declared") or {}
    if pvd.get("suggested_vram_mib"):
        lines.append(
            f"hint: declared {format_mib(pvd.get('declared_mib'))} but peak was {format_mib(pvd.get('peak_mib'))}; "
            f"next time use --vram {format_mib(pvd['suggested_vram_mib']).replace('.0G', 'G')}"
        )
    if full:
        lines += kv(
            [
                ("cwd", j.get("cwd")),
                ("host pin", j.get("host_pin")),
                ("after_ok", ",".join(str(i) for i in j.get("after_ok") or []) or None),
                ("profile key", j.get("profile_key")),
                (
                    "git",
                    (j.get("git_head") or "")[:12] + (" (dirty)" if j.get("git_dirty") else "")
                    or None,
                ),
                ("margin", j.get("margin")),
                ("retry policy", j.get("retry_policy")),
                ("log paths", j.get("log_paths")),
                ("argv", j.get("command_argv")),
            ]
        )
        env = j.get("env") or {}
        if env:
            lines.append(f"env: {len(env)} variables (secrets masked as ***; see --json)")
        events = j.get("events") or []
        if events:
            lines.append("events:")
            for ev in events:
                frm = f"{ev['from_state']} -> " if ev.get("from_state") else ""
                to = ev.get("to_state") or ev.get("type", "")
                msg = f" {ev['message']}" if ev.get("message") else ""
                lines.append(f"  {ev.get('at', '-')}  {frm}{to}{msg}")
    else:
        lines.append(
            f"more: gpuq show {j.get('job_id')} --full | gpuq logs {j.get('job_id')} --tail 50"
        )
    return lines


# --------------------------------------------------------------------------- logs / explain


def render_explain(d: dict[str, Any]) -> list[str]:
    jid, st = d.get("job_id"), d.get("state", "?")
    wait = f" {format_duration(d['waiting_s'])}" if d.get("waiting_s") is not None else ""
    summary = d.get("summary", "")
    if summary.startswith(f"job {jid} "):  # the daemon already writes a full headline
        lines = [summary]
    else:
        lines = [f"job {jid} {st}{wait}: {summary}".rstrip(": ")]
    gpus = d.get("gpus") or []
    if gpus:
        w = max(len(g["gpu"]) for g in gpus)
        for g in gpus:
            if g.get("reason"):
                lines.append(f"  {g['gpu']:<{w}}  {g['reason']}")
            else:
                lines.append(
                    f"  {g['gpu']:<{w}}  effective free {format_mib(g.get('effective_free_mib'))}"
                    f"   (short by {format_mib(g.get('short_by_mib'))})"
                )
    lines += list(d.get("notes") or [])
    return lines


def render_logs(d: dict[str, Any], *, tail: int | None) -> list[str]:
    jid, stream = d.get("job_id"), d.get("stream", "stdout")
    lines_in = d.get("lines") or []
    out: list[str] = []
    cut = d.get("truncated_lines") or 0
    if cut:
        n = (tail or len(lines_in)) + cut
        out.append(
            f"... {cut:,} earlier lines not shown (gpuq logs {jid} --tail {n}{' --stderr' if stream == 'stderr' else ''})"
        )
    note = d.get("note") or ""
    if cut:  # the remote agent also repeats the omitted count in its note
        note = re.sub(r"^\.\.\. [\d,]+ earlier lines omitted(; )?", "", note)
    if note:
        out.append(f"... {note}")
    if not lines_in:
        out.append(f"no {stream} output for job {jid}")
    out += lines_in
    return out


# --------------------------------------------------------------------------- profiles / doctor


def render_profiles(rows: Sequence[dict[str, Any]], *, empty: str) -> list[str]:
    if not rows:
        return [empty]
    body = [
        [
            r.get("project", "-"),
            r.get("profile_key", "-"),
            r.get("gpu_model", "-"),
            r.get("gpu_count", 1),
            format_mib(r.get("peak_vram_mib")),
            format_mib(r.get("average_vram_mib")),
            format_mib(r.get("oom_peak_vram_mib")),
            r.get("successful_runs", 0),
            r.get("oom_count", 0),
        ]
        for r in rows
    ]
    return [
        f"{len(rows)} profile(s)",
        *table(
            ["PROJECT", "KEY", "GPU", "N", "PEAK", "AVG", "OOM_PEAK", "RUNS", "OOMS"],
            body,
            right=[3, 7, 8],
        ),
    ]


def render_doctor(checks: Sequence[dict[str, Any]]) -> list[str]:
    errs = sum(1 for c in checks if c.get("level") == "error")
    warns = sum(1 for c in checks if c.get("level") == "warn")
    first = (
        "doctor: all checks ok"
        if not errs and not warns
        else f"doctor: {errs} error(s), {warns} warning(s)"
    )
    lines = [first]
    for c in checks:
        lines.append(
            f"  {c.get('level', 'ok').upper():<5} {c.get('name', '?')}: {c.get('message', '')}"
        )
        if c.get("hint") and c.get("level") != "ok":
            lines.append(f"        hint: {c['hint']}")
    return lines


# --------------------------------------------------------------------------- status


def status_gpu_rows(d: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for g in d.get("gpus", []):
        notes = []
        if not g.get("ok", True):
            notes.append(f"UNAVAILABLE: {g.get('error') or 'unknown'}")
        if g.get("drained_for"):
            notes.append(f"draining for job {g['drained_for']}")
        if g.get("stagger_until_job"):
            notes.append(f"stagger: job {g['stagger_until_job']} starting")
        rows.append(
            [
                g["gpu"],
                format_mib(g.get("total_mib")),
                format_mib(g.get("used_mib")),
                format_mib(g.get("managed_used_mib")),
                format_mib(g.get("external_used_mib")),
                format_mib(g.get("reserved_mib")),
                format_mib(g.get("effective_free_mib")),
                ",".join(str(i) for i in g.get("job_ids") or []) or "-",
                "; ".join(notes),
            ]
        )
    return rows


def render_status(d: dict[str, Any], project: str | None = None) -> list[str]:
    daemon = d.get("daemon", {})
    gpus = d.get("gpus", [])
    counts = d.get("project_counts", {})
    totals = d.get("totals", {})
    running = totals.get("running_jobs", sum(c.get("running", 0) for c in counts.values()))
    pending = totals.get("pending_jobs", sum(c.get("pending", 0) for c in counts.values()))
    blocked = totals.get("blocked_jobs", sum(c.get("blocked", 0) for c in counts.values()))
    rec = " (recovering: placement paused)" if daemon.get("recovering") else ""
    lines = [
        f"daemon running{rec}: {len(gpus)} GPU(s), {running} running, {pending} pending, {blocked} blocked job(s)"
    ]
    if gpus:
        lines += table(
            [
                "GPU",
                "TOTAL",
                "USED",
                "MANAGED",
                "EXTERNAL",
                "RESERVED",
                "EFF_FREE",
                "JOBS",
                "NOTES",
            ],
            status_gpu_rows(d),
        )
    for dr in d.get("drains", []):
        lines.append(
            f"drain: job {dr['job_id']} on {', '.join(dr.get('gpus', []))} ({dr.get('reason')} since {dr.get('since_at')})"
        )
    if project is not None:
        c = counts.get(project)
        if c:
            lines.append(
                f"project '{project}': {c.get('running', 0)} running, {c.get('pending', 0)} pending, {c.get('blocked', 0)} blocked"
            )
        else:
            lines.append(f"project '{project}': no running or pending jobs")
    elif counts:
        for p, c in sorted(counts.items()):
            lines.append(
                f"project '{p}': {c.get('running', 0)} running, {c.get('pending', 0)} pending, {c.get('blocked', 0)} blocked"
            )
    if daemon:
        lines.append(
            f"daemon: pid {daemon.get('pid')}, up {format_duration(daemon.get('uptime_s'))}, version {daemon.get('version')}"
        )
    lines.append("next: gpuq jobs | gpuq queue | gpuq submit --vram 40G -- COMMAND")
    return lines


def render_daemon_info(d: dict[str, Any]) -> list[str]:
    first = "daemon running" + (" (recovering: placement paused)" if d.get("recovering") else "")
    return [
        first,
        *kv(
            [
                ("pid", d.get("pid")),
                ("version", d.get("version")),
                ("schema_version", d.get("schema_version")),
                ("started", with_abs(d.get("started_at"))),
                ("uptime", format_duration(d.get("uptime_s"))),
            ]
        ),
    ]
