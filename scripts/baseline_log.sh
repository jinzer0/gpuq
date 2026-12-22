#!/usr/bin/env bash
# Phase 0: record pre-gpuq VRAM usage baseline (PLAN-1 §2.4). Read-only; never touches GPUs.
# Usage: scripts/baseline_log.sh [interval_seconds]
# Run it as a transient systemd user service so it outlives the session that started it:
#   systemd-run --user --collect --unit=gpuq-baseline --working-directory="$PWD" \
#     --setenv=PATH="$PATH" -- "$PWD/scripts/baseline_log.sh"
set -u
INTERVAL="${1:-60}"
OUT="${GPUQ_BASELINE_DIR:-$HOME/.local/share/gpuq/baseline}"
mkdir -p "$OUT"
LOCAL_CSV="$OUT/local.csv"
REMOTE_CSV="$OUT/rtx5090.csv"
HDR="timestamp,index,uuid,memory.total_mib,memory.used_mib,memory.free_mib"
[ -s "$LOCAL_CSV" ] || echo "$HDR" > "$LOCAL_CSV"
[ -s "$REMOTE_CSV" ] || echo "$HDR" > "$REMOTE_CSV"
Q="--query-gpu=timestamp,index,uuid,memory.total,memory.used,memory.free --format=csv,noheader,nounits"
while true; do
  nvidia-smi $Q -i 1,2 >> "$LOCAL_CSV" 2>/dev/null
  timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=5 rtx5090 "nvidia-smi $Q" >> "$REMOTE_CSV" 2>/dev/null
  sleep "$INTERVAL"
done
