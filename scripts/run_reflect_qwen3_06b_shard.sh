#!/usr/bin/env bash
set -euo pipefail
SHARD="$1"
ROOT="/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ"
WT="$ROOT/.worktrees/refine-audio-text-abstractions"
PY="$ROOT/.whisper312/bin/python"
export PYTHONPATH="$WT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

cd "$WT"
"$PY" -m exp.reflect_full \
  --dataset LS-dev-clean \
  --dataset LS-dev-other \
  --dataset TEDLIUM3-dev \
  --dataset LS-clean \
  --dataset LS-other \
  --dataset TEDLIUM3-test \
  --num-shards 8 \
  --shard-index "$SHARD" \
  lm --qwen-dir "$ROOT/weights/Qwen3-0.6B-Base" --lm-stage lm_qwen3_06b

