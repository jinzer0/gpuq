"""status --watch: Rich dashboard rendering and TTY dispatch."""

from __future__ import annotations

from cli_fake_daemon import status_data
from rich.console import Console

import gpuq.cli as cli_mod
from gpuq.ui import dashboard


def test_dashboard_renders_all_fields():
    con = Console(record=True, width=160, force_terminal=False)
    con.print(dashboard.build(status_data()))
    text = con.export_text()
    for needle in ("local:1", "local:2", "reserved", "eff. free", "managed", "external",
                   "drain->job 1002", "protein", "pid 4242"):  # fmt: skip
        assert needle in text, needle


def test_status_watch_uses_dashboard_in_tty(cli, daemon, monkeypatch):
    seen = {}

    def fake_watch(poll, interval):
        seen["status"] = poll()
        seen["interval"] = interval

    monkeypatch.setattr(dashboard, "watch", fake_watch)
    monkeypatch.setattr(cli_mod.o, "is_tty", lambda *_a: True)
    r = cli("status", "--watch", "--interval", "5")
    assert r.code == 0 and seen["interval"] == 5.0 and seen["status"]["gpus"]
