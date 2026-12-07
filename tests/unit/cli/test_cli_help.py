"""Quickstart snapshot + length cap, per-command help, `help --json` completeness, policy text."""

from __future__ import annotations

import json
import re

import pytest

from gpuq import SCHEMA_VERSION
from gpuq.cli import _group
from gpuq.contracts.errors import ErrorCode
from gpuq.contracts.models import JobState
from gpuq.ui import help as uhelp

ANSI = re.compile(r"\x1b\[")

QUICKSTART_UP = """\
gpuq - shared GPU job queue. Submit GPU jobs here; never run them directly.

STATE
  daemon: running
  local:1  free 23.4G, effective free 20.5G of 178.7G
  local:2  free 5.9G, effective free 2.9G of 178.7G
  (effective free = free - unused reservations - safety buffer: what a new job gets)
  project 'work' (from git/cwd): 0 running, 0 pending

WORKFLOW
  1. gpuq submit --vram 40G -- python train.py   # `--` is required
     --vram = peak VRAM per GPU incl. ~0.5-1G CUDA context; reserved = vram x (1 + margin 0.10)
     local jobs use your current env (PATH/conda: bare `python` works) and cwd; remote: see config
  2. gpuq wait <ID>     run in the background; exit 0=ok 1=failed 2=timeout
  3. gpuq show <ID>     gpuq logs <ID> --tail 50
  Pending too long? gpuq explain <ID>.   Short check (<9m): gpuq run --vram 4G -- python smoke.py

KEY OPTIONS  --gpus N  --vram auto  --after-ok ID,..  --host local  --name N
             --margin F (extra reserved fraction; 0 for vLLM)  --no-retry  --dry-run  --json
             --idempotency-key K

RULES   don't pick GPU indices - don't poll - don't shrink batch/model/precision
        vLLM: --margin 0, pin --host; B200 util 0.96 + --vram 172G, RTX 5090 util 0.94 + --vram 30G

COMMANDS
  agent-setup cancel daemon doctor explain help history jobs logs profiles
  queue retry run show status submit urgent wait

MORE    gpuq help <command> | gpuq help --json | gpuq help agents
"""


def test_quickstart_snapshot_daemon_up(cli, daemon):
    for argv in (["help"], []):
        r = cli(*argv)
        assert r.code == 0
        assert r.out == QUICKSTART_UP
        assert r.err == ""


def test_quickstart_daemon_down_static_and_no_autostart(cli, cli_env):
    r = cli()
    assert r.code == 0
    assert "daemon: not running" in r.out and "gpuq daemon start" in r.out
    assert "WORKFLOW" in r.out and "gpuq help agents" in r.out
    assert cli_env.autostart_calls == []  # never auto-starts the daemon


def test_quickstart_line_cap_and_no_color(cli, daemon):
    for argv in ([], ["help"]):
        r = cli(*argv)
        assert len(r.out.splitlines()) <= 60
        assert not ANSI.search(r.out)
    # many GPUs must not break the cap
    from cli_fake_daemon import gpu, status_data

    def many(a):
        d = status_data(a.get("project"))
        d["gpus"] = [gpu(f"h{i}:{i}") for i in range(20)]
        return d

    daemon.on("status", many)
    r = cli()
    assert len(r.out.splitlines()) <= 60 and "more GPUs" in r.out


def test_help_command_sections(cli):
    r = cli("help", "submit")
    assert r.code == 0
    for section in ("USAGE", "OPTIONS", "EXAMPLES", "EXIT CODES", "COMMON MISTAKES"):
        assert section in r.out
    assert "gpuq submit [OPTIONS] -- COMMAND..." in r.out
    assert "--idempotency-key" in r.out and "--retry-on-oom, --no-retry" in r.out
    assert "vLLM" in r.out  # coordinator addition: vLLM note in common mistakes
    assert r.out.count("  gpuq submit ") >= 3  # 2-3 examples
    assert cli("submit", "--help").out == r.out  # --help routes to the same text
    assert cli("wait", "-h").out == cli("help", "wait").out


@pytest.mark.parametrize("name", sorted(_group().commands))
def test_every_command_has_help(cli, name):
    r = cli("help", name)
    assert r.code == 0 and "EXAMPLES" in r.out and "EXIT CODES" in r.out
    assert uhelp.COMMAND_DOCS[name]["examples"], f"{name}: add examples"
    assert not ANSI.search(r.out)


def test_help_agents(cli):
    r = cli("help", "agents")
    assert r.code == 0
    assert r.out.startswith("# GPU Experiment Execution Policy")
    for needle in (
        "Never launch GPU experiments directly",
        "gpuq submit --project NAME --vram GPU_PEAK_VRAM -- COMMAND",
        "Use --urgent ONLY when the user explicitly asks",
        "Never reduce batch size, model size, dataset size, or precision",
        "Do not terminate other users' processes.",
        "gpu_memory_utilization explicitly",
        "total GPU memory x utilization",
        "--margin 0",
        "pin --host",
        "gpu_memory_utilization=0.96 --vram 172G",
        "gpu_memory_utilization=0.94 --vram 30G",
    ):
        assert needle in " ".join(r.out.split()), needle


def test_help_unknown_topic_suggests(cli):
    r = cli("help", "submt")
    assert r.code == 3 and "Did you mean: submit" in r.err


def _all_option_names(group):
    for name, cmd in group.commands.items():
        cmds = list(cmd.commands.items()) if hasattr(cmd, "commands") else [(name, cmd)]
        for cname, c in cmds:
            for p in c.params:
                if getattr(p, "param_type_name", "") == "option":
                    yield cname, [*p.opts, *p.secondary_opts]


def test_help_json_complete(cli, daemon):
    r = cli("help", "--json")
    assert r.code == 0 and not ANSI.search(r.out)
    d = json.loads(r.out)
    assert d["schema_version"] == SCHEMA_VERSION
    group = _group()
    by_name = {c["name"]: c for c in d["commands"]}
    assert set(by_name) == set(group.commands)  # every command
    assert {s["name"] for s in by_name["daemon"]["subcommands"]} == {
        "daemon start",
        "daemon stop",
        "daemon status",
    }
    subs = {s["name"]: s for s in by_name["daemon"]["subcommands"]}
    assert {c["name"] for c in d["commands"]} >= {"submit", "daemon"}
    for cname, names in _all_option_names(group):
        info = by_name[cname] if cname in by_name else subs[f"daemon {cname}"]
        have = {n for o in info["options"] for n in o["names"]}
        assert set(names) <= have, (cname, names)  # every option
    # types / defaults come from the definitions
    opts = {n: o for o in by_name["submit"]["options"] for n in o["names"]}
    assert opts["--gpus"]["type"] == "int" and opts["--gpus"]["default"] == 1
    assert opts["--no-retry"]["type"] == "flag" and opts["--retry-on-oom"]["default"] is True
    assert by_name["wait"]["arguments"][0]["name"] == "JOB_IDS" or by_name["wait"]["arguments"]
    # every error code, state and exit code
    assert {e["code"] for e in d["error_codes"]} == {c.value for c in ErrorCode}
    assert {e["code"]: e["exit_code"] for e in d["error_codes"]}["JOB_NOT_FOUND"] == 4
    assert d["states"] == [s.value for s in JobState]
    assert set(d["exit_codes"]) == {"0", "1", "2", "3", "4", "5"}
    assert "reserved_h" in json.dumps(d["json_conventions"])


def test_help_json_via_env(cli, monkeypatch):
    monkeypatch.setenv("GPUQ_OUTPUT", "json")
    assert json.loads(cli("help").out)["commands"]


def test_version(cli):
    assert cli("--version").out == f"gpuq 0.1.0 (schema_version {SCHEMA_VERSION})\n"
