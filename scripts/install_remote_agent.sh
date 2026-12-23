#!/usr/bin/env bash
# Install the gpuq agent on a remote host (PLAN §12.3). Same as `gpuq remote-install <host>`,
# which also works for pip/uv-tool installs; this script is for source checkouts.
#
#   scripts/install_remote_agent.sh <ssh-host>
#
# Copies gpuq_agent.py, jobdir.py and shim.py into ~/.local/share/gpuq/agent/ on the host
# (override with GPUQ_REMOTE_DIR, relative to the remote $HOME) and verifies the install
# by running `python3 gpuq_agent.py version`. Requires non-interactive ssh (BatchMode).
set -euo pipefail

if [[ $# -ne 1 || "$1" == -* ]]; then
    echo "usage: $0 <ssh-host>" >&2
    exit 64
fi
HOST="$1"
REMOTE_DIR="${GPUQ_REMOTE_DIR:-.local/share/gpuq/agent}"  # relative to remote $HOME

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILES=(
    "$ROOT/src/gpuq/agent/gpuq_agent.py"
    "$ROOT/src/gpuq/contracts/jobdir.py"
    "$ROOT/src/gpuq/executor/shim.py"
)
for f in "${FILES[@]}"; do
    if [[ ! -f "$f" ]]; then
        echo "error: missing $f" >&2
        exit 66
    fi
done

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=5)

echo "==> creating ~/$REMOTE_DIR and ~/.local/share/gpuq/jobs on $HOST"
ssh "${SSH_OPTS[@]}" "$HOST" \
    "mkdir -p -m 700 \"\$HOME/\"'$REMOTE_DIR' \"\$HOME/.local/share/gpuq/jobs\" && chmod 700 \"\$HOME/.local/share/gpuq\""

echo "==> copying agent files"
scp -q "${SSH_OPTS[@]}" "${FILES[@]}" "$HOST:$REMOTE_DIR/"

ssh "${SSH_OPTS[@]}" "$HOST" \
    "cd \"\$HOME/\"'$REMOTE_DIR' && chmod 755 gpuq_agent.py shim.py && chmod 644 jobdir.py"

echo "==> verifying"
ssh "${SSH_OPTS[@]}" "$HOST" "python3 \"\$HOME/\"'$REMOTE_DIR/gpuq_agent.py' version"
echo
echo "installed on $HOST:~/$REMOTE_DIR"
