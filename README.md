# gpuq

[![CI](https://github.com/jinzer0/gpuq/actions/workflows/ci.yml/badge.svg)](https://github.com/jinzer0/gpuq/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**A VRAM-based GPU job queue for AI coding agents on shared GPU servers.**

You have a few GPUs on a lab server and several research projects, each driven by a coding agent (Claude Code, Codex, ...). Every agent wants "a free GPU", and they collide: two jobs on the same card, an OOM, an idle GPU nobody noticed. With gpuq, agents never pick GPUs. They submit a command with its peak VRAM, and gpuq packs jobs onto your GPUs by free memory, several per GPU when they fit.

```console
$ gpuq submit --vram 40G -- python train.py --lr 1e-4
job 12 submitted: STARTING on local:1
project: protein-research
vram: reserved 44.0G per GPU x1, declared/estimated peak 40.0G
next: gpuq wait 12   (output: gpuq logs 12 --tail 50)
$ gpuq wait 12          # agents run this in the background; exit 0 ok, 1 failed, 2 timeout
```

- **Packs by VRAM, not by GPU.** Small jobs share a GPU; a large job waiting at the head of the queue does not block small ones (backfill). A job waiting 6h gets GPUs drained for it.
- **Built for agents.** `gpuq` alone prints a quickstart with the live GPU state. Every command has `--json`, errors carry a code and a `hint:`, and exit codes are stable. `gpuq agent-setup claude|codex` adds a short pointer block to `CLAUDE.md` / `AGENTS.md`.
- **Safe on a shared machine.** It only ever uses the GPU indices you list. It never kills other users' processes, never preempts or moves a running job, and never changes your batch size, model or precision. Memory used by anyone else is subtracted from what it places.
- **Local and SSH hosts.** A GPU on another machine is driven through a small stdlib-only agent over SSH; nothing else is installed there.
- **Jobs outlive the daemon.** Each job runs under its own detached shim that records the exit code; restarting or upgrading gpuq never stops an experiment.
- **No root, no unit files.** Per-user install. The daemon starts on demand.

Requirements: Linux, NVIDIA driver, Python >= 3.11 (uv can provide it). Each user runs their own gpuq for the GPUs assigned to them.

## Quick start

**1. Install**

```bash
uv tool install git+https://github.com/jinzer0/gpuq     # or: pipx install git+https://github.com/jinzer0/gpuq
```

This installs the `gpuq` command. (A PyPI release as `gpuq-schedule` is planned. Prefer `uv tool`/`pipx` over plain `pip`: an unrelated PyPI package named `gpuq` uses the same module name.)

**2. List your GPUs** in `~/.config/gpuq/config.yaml`. gpuq has no built-in GPUs and uses only the indices listed here (the `nvidia-smi` index):

```yaml
hosts:
  local:
    type: local
    safety_buffer_mib: 2048          # kept free on every GPU of this host
    gpus:
      - {physical_index: 1, model: A100}
      - {physical_index: 2, model: A100}
```

**3. Check**

```bash
gpuq doctor          # config, daemon, GPUs, systemd, agent blocks
gpuq                 # quickstart + live state
```

**4. Point your agents at it.** In each research project:

```bash
gpuq agent-setup claude   # Claude Code: marked gpuq block in CLAUDE.md
gpuq agent-setup codex    # Codex (and other AGENTS.md readers): AGENTS.md
gpuq agent-setup all      # both
```

The block tells agents to submit through gpuq and to read `gpuq help agents` for the full policy. After upgrading gpuq, `gpuq agent-setup` with no argument refreshes the blocks that are already there.

## Using it

```bash
gpuq submit --vram 40G -- python train.py --lr 1e-4           # `--` is required
gpuq submit --gpus 2 --vram 60G -- torchrun --nproc_per_node=2 train.py   # --vram is per GPU
gpuq submit --vram auto --name exp-01 -- python train.py      # reuse the measured peak of exp-01
gpuq submit --vram 20G --after-ok 12,13 -- python analyze.py  # run after 12 and 13 succeed
gpuq run --vram 4G -- python smoke.py   # short synchronous check (< 9 min)

gpuq wait 12                            # exit 0 completed, 1 failed/oom/cancelled, 2 timeout
gpuq show 12 | gpuq logs 12 --tail 50 | gpuq explain 12 | gpuq cancel 12
gpuq status [--watch] | gpuq queue | gpuq jobs | gpuq history | gpuq profiles
gpuq help <command> | gpuq help agents | gpuq help --json
```

Local jobs run with the submitter's environment and working directory, so a bare `python` resolves to the active conda/venv. `CUDA_VISIBLE_DEVICES` is set by gpuq.

**What to pass as `--vram`:** the peak memory the process holds on one GPU, including ~0.5–1G of CUDA context. Programs that preallocate GPU memory at startup hold that amount regardless of model size, so declare the preallocated amount. gpuq reserves `ceil(vram × 1.10)` (`--margin` changes the 10%) and records the observed peak: `gpuq show` prints `peak X / declared Y`, and `--vram auto` reuses it next time.

**OOM:** a job that runs out of memory is retried once automatically with a 1.25× reservation (`--no-retry` turns this off). After that, `gpuq show` suggests a `gpuq retry ID --vram X`.

Every command supports `--json` (or `GPUQ_OUTPUT=json`). Errors print `error[CODE]: …` and a `hint:` line. Exit codes: 0 ok, 1 job failed, 2 timeout, 3 usage, 4 not found, 5 daemon unavailable.

## Configuration

`~/.config/gpuq/config.yaml` (or `$GPUQ_CONFIG`). The full annotated example with every default is [`configs/example.yaml`](configs/example.yaml).

**The daemon re-reads the file a few seconds after you save it; no restart.** Adding a GPU index (say, borrowing a labmate's idle GPU) makes it usable at once. Removing one stops new placements there; jobs already on it run to the end. An invalid edit is ignored, the previous config stays in effect, and `gpuq doctor` reports the error. Only `storage` paths need a restart.

- **`hosts`**: the allowlist. An optional `uuid` per GPU (`nvidia-smi --query-gpu=index,uuid --format=csv`) pins it: if the index ever points at a different card, that GPU is disabled.
- **SSH hosts**: add the host, then install the agent on it (needs `python3` and key-based ssh):

  ```yaml
  hosts:
    workstation:
      type: ssh
      hostname: workstation          # anything `ssh` accepts, incl. ~/.ssh/config aliases
      safety_buffer_mib: 1024
      gpus:
        - {physical_index: 0, model: RTX5090}
  ```
  ```bash
  gpuq remote-install workstation    # copies the agent to ~/.local/share/gpuq/agent/ there
  ```
- **`projects`**: local hosts are open to every project; **an SSH host only to projects that enable it**, with their remote paths. Code and data are not synced and results stay on the remote host:

  ```yaml
  projects:
    protein-research:                # project = git repo name of the submitting cwd
      workstation: {enabled: true, working_directory: /home/me/protein,
                    python: /home/me/miniconda3/envs/research/bin/python}
  ```

  For remote jobs a leading `python`/`python3` is replaced by the project's `python`, the cwd is mapped to `working_directory`, and only experiment-related env vars are forwarded (`HF_*`, `WANDB_*`, `TORCH*`, `NCCL_*`, secrets, …), never `PATH`, `HOME` or `CONDA_*`.
- **`scheduler`**: `placement_policy` (`unified_pool` | `local_first`), drain threshold (6h), start stagger, poll intervals.
- **`memory`**: reservation margin, OOM retry policy, OOM stderr patterns.
- **`storage`**: database, job dirs, socket. Finished jobs and their logs are deleted after 30 days; VRAM profiles are kept.

## How it works

```text
gpuq CLI ──Unix socket──▶ daemon ──▶ scheduler (CP-SAT knapsack, best-fit fallback)
                             │
                             ├─ NVML (local GPUs)          ├─ shim per job (local)
                             └─ gpuq-agent over SSH ───────┴─ shim per job (remote)
```

- **Effective free** of a GPU = NVML free memory − the not-yet-used part of gpuq's reservations − the host's safety buffer. A job is placed only where its reservation fits; the placement maximizes the total VRAM placed.
- **Startup stagger:** on one GPU, a new job starts only after the previous one's memory has settled, so programs that size themselves from free memory at startup do not collide.
- **Recovery:** after a daemon restart, every active job is reconciled from its shim's records before anything new is placed. A reservation is released only on definite evidence that the job is gone (a reboot is detected by boot id).
- **Daemon lifetime:** the daemon starts on the first command that needs it (or `gpuq daemon start`). With a systemd user manager it runs as a transient user service (`systemd-run --user`, nothing installed), so it survives the end of the terminal or agent session that started it. Agent launchers kill their whole process tree on exit, which `setsid` does not escape. Without systemd it falls back to a plain detached process and `gpuq doctor` warns. Keep `loginctl enable-linger` on to survive logout. `GPUQ_SYSTEMD=0` disables the service.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `error[DAEMON_UNAVAILABLE]` | `gpuq daemon start`; see `~/.local/share/gpuq/daemon.log`. |
| Job stays PENDING | `gpuq explain ID`: per-GPU shortfall, drain state, dependencies. |
| GPU shows `UNAVAILABLE` | NVML query failed or a pinned UUID changed; nothing new is placed there. `gpuq doctor`. |
| SSH host `UNAVAILABLE` | SSH or agent problem. Remote jobs keep running and keep their reservations. Check `ssh -o BatchMode=yes HOST true`; re-run `gpuq remote-install HOST` after upgrading gpuq. |
| Job flagged `state_uncertain` / `host_unreachable` | Its state could not be verified. The reservation is held until evidence arrives; nothing is killed. |
| After a reboot | Jobs died with the machine. The daemon sees the new boot id, marks them FAILED and releases their reservations. |

Upgrading: `uv tool upgrade gpuq-schedule` (or reinstall from git), then `gpuq daemon stop` (running jobs keep running; the next command starts the new daemon) and `gpuq remote-install HOST` for each SSH host.

## Development

```bash
git clone https://github.com/jinzer0/gpuq && cd gpuq
uv sync
uv run pytest                                   # unit + integration + simulation; no GPU, no SSH
uv run ruff check src tests && uv run ruff format src tests
```

Tests use fakes and temporary directories; they never touch real GPUs, SSH or `~/.local/share/gpuq`. Design documents (in Korean): [`docs/PLAN-1.md`](docs/PLAN-1.md) (spec), [`docs/IMPL-PLAN.md`](docs/IMPL-PLAN.md) (implementation notes), [`docs/contracts.md`](docs/contracts.md) (component contracts). Contributor notes: [`CLAUDE.md`](CLAUDE.md).

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
