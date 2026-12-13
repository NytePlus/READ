#!/usr/bin/env bash
set -euo pipefail
SHARD="$1"
ROOT=/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ
WT=$ROOT/.worktrees/refine-audio-text-abstractions
PY_W=$ROOT/.whisper312/bin/python
export PYTHONPATH="$WT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$WT"
for ds in LS-clean LS-other TEDLIUM3-test SWBD-test ASRU-test; do
  echo "[$(date '+%F %T')] shard=$SHARD START segments $ds"
  "$PY_W" -m exp.reflect_table2 --dataset "$ds" --num-shards 4 --shard-index "$SHARD" segments
done
echo "[$(date '+%F %T')] shard=$SHARD DONE_ALL_TEST_SEG"
