# gpuq

A lightweight, VRAM-based GPU job queue shared by several research projects. Its primary users are **AI coding agents**: they submit experiments to `gpuq` instead of picking GPUs themselves, and gpuq packs jobs onto GPUs by available VRAM.

- Spec: [`docs/PLAN-1.md`](docs/PLAN-1.md) · implementation split and Phase 0 notes: [`docs/IMPL-PLAN.md`](docs/IMPL-PLAN.md) · component contracts: [`docs/contracts.md`](docs/contracts.md)
- gpuq uses only the GPUs listed in its config (by nvidia-smi index; a UUID pin is optional). The example config ([`configs/example.yaml`](configs/example.yaml)) shows the setup it was built for: two local B200s (GPU 1 and 2 of 8) and one RTX 5090 on an SSH host `rtx5090`.

## How it works

```text
gpuq CLI ──Unix socket──▶ daemon ──▶ scheduler (CP-SAT knapsack, BFD fallback)
                             │
                             ├─ NVML (local GPUs 1,2)      ├─ shim per job (local)
                             └─ gpuq-agent over SSH ───────┴─ shim per job (rtx5090)
```

- **Reservations:** each job reserves `ceil(peak × (1 + margin))` MiB per GPU (default margin 0.10). A GPU's *effective free* is its NVML free memory minus the unused part of reservations minus a per-host safety buffer. Jobs are placed only where they fit. Many jobs may share one GPU.
- **Placement:** maximizes the total estimated VRAM placed. Backfill is built in: a big job at the head of the queue does not block small ones. A job waiting **6h** (or submitted with `--urgent`) gets GPUs *drained* for it. On a given GPU, job startups are staggered so jobs that measure free memory while starting do not collide.
- **Jobs survive daemon restarts:** each job runs under a detached shim that records its exit code. The daemon reconciles on startup. A reservation is released only on definite evidence that the job is gone.
- **Never:** kills other users' processes, preempts or moves running jobs, or changes batch size, model or precision.

## Install

```bash
uv tool install gpuq-schedule             # or: pipx install gpuq-schedule / pip install gpuq-schedule
# not on PyPI yet? uv tool install git+https://github.com/jinzer0/gpuq
gpuq doctor                               # checks config, daemon, GPUs, agent blocks

# each SSH host: copies the stdlib-only agent to ~/.local/share/gpuq/agent/ (needs python3 there)
gpuq remote-install rtx5090
```

The PyPI package is `gpuq-schedule`; the command is `gpuq`. Linux with NVIDIA drivers and Python >= 3.11 (uv fetches one if needed). Prefer `uv tool`/`pipx`: an unrelated PyPI package also named `gpuq` uses the same module name. Upgrade with `uv tool upgrade gpuq-schedule`, then `gpuq daemon stop` (jobs keep running) and re-run `gpuq remote-install` for each SSH host.

Development: `git clone https://github.com/jinzer0/gpuq && cd gpuq && uv sync && uv run pytest`.

There is no systemd unit to install. The daemon starts automatically on the first command that needs it (`submit`, `run`, `wait` …), or manually with `gpuq daemon start`. On Linux with a systemd user manager it is started as a transient user service (`systemd-run --user`, nothing installed), so it keeps running after the terminal or agent session that started it ends (session managers kill their whole process tree, which `setsid` does not escape); without one it falls back to a plain detached process and `gpuq doctor` warns. `GPUQ_SYSTEMD=0` disables this. Keep `loginctl enable-linger` on so it also survives logout. For start at boot, add a user crontab entry: `@reboot $HOME/.local/bin/gpuq daemon start`.

## Configure

`~/.config/gpuq/config.yaml` (template: [`configs/example.yaml`](configs/example.yaml); gpuq has no built-in hosts, so list the GPU indices it may use; env `GPUQ_CONFIG` overrides the path). The daemon re-reads the file within a few seconds of an edit; no restart needed. Adding a GPU index (e.g. borrowing a labmate's idle GPU) makes it usable at once; removing one stops new placements there while jobs already on it run to the end. An invalid edit is ignored (the previous config stays in effect) and reported by `gpuq doctor`. Only `storage` paths need a restart (`gpuq daemon stop`; running jobs keep running either way).

- `hosts`: the allowlist of GPU indices. An optional `uuid` per GPU pins it: a mismatch disables that GPU.
- `projects`: local hosts are allowed for every project. **SSH hosts only when enabled per project**, with remote paths. There is no code or data sync, and results stay on the remote host:

  ```yaml
  projects:
    protein-research:
      local:   {working_directory: /home/me/protein}
      rtx5090: {enabled: true, working_directory: /home/<remote-user>/protein,
                python: /home/<remote-user>/miniconda3/envs/research/bin/python}
  ```

  For remote jobs, a leading `python`/`python3` in the command is replaced by the project's remote `python`. The cwd is mapped from the local to the remote `working_directory`. Only experiment-related env vars are forwarded (`HF_*`, `WANDB_*`, `TORCH*`, `NCCL_*`, secrets …), never `PATH`, `HOME` or `CONDA_*`.
- `scheduler`: `placement_policy` (`unified_pool` | `local_first`), drain threshold, stagger timings, poll intervals.
- `memory`: margin, OOM retry policy (default: 1 automatic retry at ×1.25 reservation), OOM stderr patterns.
- `storage`: DB, job dirs, socket, retention (finished jobs and their logs are deleted after 30 days; VRAM profiles are kept).

## Use

```bash
gpuq                                   # agent quickstart + live state (start here)
gpuq submit --vram 40G -- python train.py --lr 1e-4
gpuq submit --gpus 2 --vram 60G -- torchrun --nproc_per_node=2 train.py   # --vram is per GPU
gpuq submit --vram auto --name exp-01 -- python train.py   # reuse the measured peak of exp-01
gpuq submit --vram 20G --after-ok 12,13 -- python analyze.py
gpuq wait 12                           # exit 0 completed, 1 failed/oom/cancelled, 2 timeout
gpuq logs 12 --tail 50 | gpuq show 12 | gpuq explain 12 | gpuq cancel 12
gpuq run --vram 4G -- python smoke.py  # short synchronous check (< 9 min)
gpuq status [--watch] | gpuq queue | gpuq jobs | gpuq history | gpuq profiles
gpuq help <command> | gpuq help --json | gpuq help agents
```

Every command supports `--json` (or `GPUQ_OUTPUT=json`). Errors print `error[CODE]: …` plus a `hint:` line. Exit codes: 0 ok, 1 job failed, 2 timeout, 3 usage, 4 not found, 5 daemon unavailable.

**`--vram`** is what the process actually holds on the GPU at its peak. Programs that preallocate GPU memory at startup hold that amount regardless of model size, so declare the preallocated amount. After each job, `gpuq show` prints `peak X / declared Y`.

## AI coding agents

Run `gpuq agent-setup` in each research project. It inserts a short marked block into `CLAUDE.md` / `AGENTS.md` that points agents to `gpuq` and `gpuq help agents` (the full policy). Re-running updates the block in place; `gpuq doctor` reports outdated blocks. Agents should run `gpuq wait <ID>` in the background (Claude Code: `run_in_background`) instead of polling.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `error[DAEMON_UNAVAILABLE]` | `gpuq daemon start`; see `~/.local/share/gpuq/daemon.log`. |
| Job stays PENDING | `gpuq explain ID` shows the per-GPU shortfall, drain state and dependency status. |
| GPU shows `UNAVAILABLE` | NVML query failed or a pinned UUID changed: nothing new is placed there. Check `gpuq doctor`. |
| rtx5090 `UNAVAILABLE` | SSH or agent problem; remote jobs keep running and keep their reservations. Re-run `gpuq remote-install rtx5090` after upgrading gpuq. |
| Job flagged `state_uncertain` / `host_unreachable` | Its state could not be verified. The reservation is held until evidence arrives; nothing is killed. |
| OOM | The job is retried once automatically with ×1.25 reservation (unless `--no-retry`). Then `gpuq show ID` shows the observed peak and a suggested `gpuq retry ID --vram X`. |
| Jobs and daemon after a reboot | Jobs died with the machine. The daemon detects the new boot id, marks them FAILED and releases their reservations. |

## Development

```bash
uv run pytest                      # unit + integration + simulation (no GPU, no SSH)
uv run ruff check src tests && uv run ruff format src tests
```

Tests never touch real GPUs, SSH or `~/.local/share/gpuq`. See [`CLAUDE.md`](CLAUDE.md).

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
