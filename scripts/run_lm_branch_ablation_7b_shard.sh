#!/usr/bin/env bash
set -euo pipefail
SHARD="$1"
ROOT="/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ"
PY="$ROOT/.whisper312/bin/python"
export PYTHONPATH="$ROOT/.worktrees/refine-audio-text-abstractions:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
"$PY" -u "$ROOT/scripts/run_lm_branch_ablation_7b.py" "$SHARD" 8

