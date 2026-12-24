"""agent-setup: claude/codex/all choice, marker block insert/update, idempotency, doctor."""

# ruff: noqa: E501 - canned data literals

from __future__ import annotations

import json
import subprocess

from gpuq import agent_setup as ag

BEGIN, END = "<!-- gpuq:begin v1 -->", "<!-- gpuq:end -->"


def block_of(text: str) -> str:
    s = text.index("<!-- gpuq:begin")
    return text[s : text.index(END) + len(END)]


def test_creates_claude_md_for_claude(cli, cli_env):
    r = cli("agent-setup", "claude")
    assert r.code == 0 and r.out.splitlines()[0] == "gpuq block created in CLAUDE.md"
    text = (cli_env.work / "CLAUDE.md").read_text()
    assert text.startswith(BEGIN) and text.rstrip().endswith(END)
    assert not (cli_env.work / "AGENTS.md").exists()
    assert "gpuq help agents" in text and "gpuq wait <ID>" in text
    assert len(text.strip().splitlines()) <= 7  # "~5 lines" + markers


def test_idempotent(cli, cli_env):
    cli("agent-setup", "claude")
    first = (cli_env.work / "CLAUDE.md").read_text()
    r = cli("agent-setup", "claude")
    assert r.out.splitlines()[0].startswith("gpuq block already up to date")
    assert (cli_env.work / "CLAUDE.md").read_text() == first
    assert first.count("gpuq:begin") == 1


def test_appends_to_existing_files_and_preserves_content(cli, cli_env):
    (cli_env.work / "CLAUDE.md").write_text("# Project\n\nSome rules.\n")
    (cli_env.work / "AGENTS.md").write_text("# Agents\n")
    r = cli("agent-setup", "all")
    assert r.code == 0
    for name, head in (("CLAUDE.md", "# Project\n\nSome rules.\n"), ("AGENTS.md", "# Agents\n")):
        t = (cli_env.work / name).read_text()
        assert t.startswith(head) and BEGIN in t and END in t
    before = [(cli_env.work / n).read_text() for n in ("CLAUDE.md", "AGENTS.md")]
    cli("agent-setup")  # no agent: refreshes the files that have a block
    assert before == [(cli_env.work / n).read_text() for n in ("CLAUDE.md", "AGENTS.md")]


def test_updates_outdated_block_in_place(cli, cli_env):
    old = "intro\n\n<!-- gpuq:begin -->\n## GPU jobs\nold text\n<!-- gpuq:end -->\n\nTrailing section\n"
    (cli_env.work / "CLAUDE.md").write_text(old)
    assert ag.block_status(old) == "outdated"
    r = cli("agent-setup")
    assert r.out.splitlines()[0] == "gpuq block updated in CLAUDE.md"
    t = (cli_env.work / "CLAUDE.md").read_text()
    assert t.startswith("intro\n\n") and t.endswith("\n\nTrailing section\n")
    assert "old text" not in t and block_of(t) == ag.render_block()
    assert ag.block_status(t) == "current"


def test_codex_and_claude_choices(cli, cli_env):
    (cli_env.work / "CLAUDE.md").write_text("# c\n")
    (cli_env.work / "AGENTS.md").write_text("# a\n")
    cli("agent-setup", "codex")
    assert BEGIN not in (cli_env.work / "CLAUDE.md").read_text()
    assert BEGIN in (cli_env.work / "AGENTS.md").read_text()
    cli("agent-setup", "claude")
    assert BEGIN in (cli_env.work / "CLAUDE.md").read_text()


def test_codex_creates_only_agents_md(cli, cli_env):
    r = cli("agent-setup", "codex")
    assert r.out.splitlines()[0] == "gpuq block created in AGENTS.md"
    assert (cli_env.work / "AGENTS.md").exists() and not (cli_env.work / "CLAUDE.md").exists()


def test_all_creates_both(cli, cli_env):
    cli("agent-setup", "all")
    assert all(BEGIN in (cli_env.work / n).read_text() for n in ("CLAUDE.md", "AGENTS.md"))


def test_no_agent_and_no_block_asks_to_choose(cli, cli_env):
    (cli_env.work / "CLAUDE.md").write_text("# project rules\n")  # no block yet
    r = cli("agent-setup")
    assert r.code == 3
    assert "gpuq agent-setup claude | codex | all" in r.err
    assert (cli_env.work / "CLAUDE.md").read_text() == "# project rules\n"
    assert not (cli_env.work / "AGENTS.md").exists()


def test_no_agent_refreshes_only_files_with_a_block(cli, cli_env):
    (cli_env.work / "CLAUDE.md").write_text("# c\n")
    (cli_env.work / "AGENTS.md").write_text("<!-- gpuq:begin v0 -->\nold\n<!-- gpuq:end -->\n")
    r = cli("agent-setup")
    assert r.out.splitlines()[0] == "gpuq block updated in AGENTS.md"
    assert (cli_env.work / "CLAUDE.md").read_text() == "# c\n"


def test_unknown_agent_is_a_usage_error(cli, cli_env):
    r = cli("agent-setup", "cursor")
    assert r.code == 3 and "claude | codex | all" in r.err
    assert list(cli_env.work.iterdir()) == []


def test_json_output(cli, cli_env):
    d = json.loads(cli("agent-setup", "claude", "--json").out)
    assert d["files"][0]["action"] == "created" and d["block_version"] == ag.BLOCK_VERSION
    assert d["schema_version"] == 1


def test_broken_markers_are_an_error_not_a_rewrite(cli, cli_env):
    (cli_env.work / "CLAUDE.md").write_text("x\n<!-- gpuq:begin v1 -->\nno end\n")
    r = cli("agent-setup", "claude")
    assert r.code == 3 and "hint:" in r.err
    assert (cli_env.work / "CLAUDE.md").read_text() == "x\n<!-- gpuq:begin v1 -->\nno end\n"


def test_uses_git_root(cli, cli_env):
    repo = cli_env.tmp / "repo"
    (repo / "pkg").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    import os

    os.chdir(repo / "pkg")
    cli("agent-setup", "claude")
    assert (repo / "CLAUDE.md").exists() and not (repo / "pkg" / "CLAUDE.md").exists()


def test_only_modifies_files_when_invoked(cli, daemon, cli_env):
    for argv in (["doctor"], [], ["help"], ["status"]):
        cli(*argv)
    assert list(cli_env.work.iterdir()) == []


def test_doctor_detects_missing_outdated_current(cli, daemon, cli_env):
    daemon.on("doctor", {"checks": []})
    r = cli("doctor")
    assert "WARN  agent-block: no CLAUDE.md or AGENTS.md" in r.out
    assert "gpuq agent-setup claude | codex | all" in r.out
    (cli_env.work / "CLAUDE.md").write_text("# nothing here\n")
    r = cli("doctor")
    assert "gpuq block is missing" in r.out and "run: gpuq agent-setup claude" in r.out
    (cli_env.work / "CLAUDE.md").write_text("<!-- gpuq:begin v0 -->\nold\n<!-- gpuq:end -->\n")
    r = cli("doctor")
    assert "gpuq block is outdated" in r.out and "hint: run: gpuq agent-setup" in r.out
    cli("agent-setup")
    r = cli("doctor")
    assert "gpuq block is current (v1)" in r.out and r.code == 0
