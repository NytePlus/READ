#!/usr/bin/env bash
set -euo pipefail
ROOT="/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ"
PY="$ROOT/.whisper312/bin/python"
RUN_DIR="$ROOT/exp/results/asru-lang-zh-prompt"
export PYTHONPATH="$ROOT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
export PYTHONUNBUFFERED=1

cd "$ROOT"
for SYS in large-v3 medium; do
  pids=()
  for s in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$s "$PY" -m exp.reproduce \
      --run-dir "$RUN_DIR" \
      --dataset ASRU-test \
      --num-shards 8 \
      --shard-index "$s" \
      asr "$SYS" --batch-size 32 &
    pids+=($!)
  done
  fail=0
  for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
  done
  if [ "$fail" -ne 0 ]; then
    exit "$fail"
  fi
done

