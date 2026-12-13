#!/usr/bin/env bash
set -euo pipefail
S="$1"
N="${2:-4}"
ROOT=/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ
PY="$ROOT/.whisper312/bin/python"
PP="$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
LOGDIR="$ROOT/exp/runs/asru-4x4090"
mkdir -p "$LOGDIR"
cd "$ROOT"
export PYTHONPATH="$PP" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for stage in "asr nbest --batch-size 8" "asr large-v3 --batch-size 16" "asr medium --batch-size 16" "asr omni" "read table1" "read table2"; do
  echo "=== [$(date +%F_%T)] shard $S/$N START $stage ===" | tee -a "$LOGDIR/shard${S}.log"
  "$PY" -u -m exp.reproduce --dataset ASRU-test --num-shards "$N" --shard-index "$S" $stage >> "$LOGDIR/shard${S}.log" 2>&1
  echo "=== [$(date +%F_%T)] shard $S/$N DONE $stage ===" | tee -a "$LOGDIR/shard${S}.log"
done
