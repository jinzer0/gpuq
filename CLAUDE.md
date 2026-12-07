# gpuq — development notes

VRAM-based multi-project GPU job queue for AI coding agents.

- Spec: `docs/PLAN-1.md` (FROZEN). Work split: `docs/IMPL-PLAN.md`. Contracts: `docs/contracts.md`.
- Python ≥ 3.11, managed with uv: `uv sync`, `uv run pytest`, `uv run ruff check src tests`, `uv run ruff format src tests`.
- Memory is integer MiB everywhere; GPUs are written `host:index`.
- `src/gpuq/contracts/`, `src/gpuq/config.py`, `tests/fakes.py`, `tests/conftest.py`, `pyproject.toml` are coordinator-owned: do not edit from a task branch.

## Safety (development and tests)

- Only local GPUs 1 and 2 may ever be used; never GPUs 0, 3–7. Unit/integration tests use fakes and never touch real GPUs, SSH or a long-running daemon.
- Never kill, signal or inspect-and-modify processes not started by the test itself.
- Never write to the real `~/.local/share/gpuq` or `~/.config/gpuq` from tests; use the `config` fixture.
