#!/usr/bin/env bash
set -euo pipefail
ROOT="/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ"
PY="$ROOT/.whisper312/bin/python"
export PYTHONPATH="$ROOT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
export PYTHONUNBUFFERED=1

cd "$ROOT"

# Step 1: Whisper large-v3 beam=60 nbest (with language="zh" + initial_prompt)
pids=()
for s in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$s "$PY" -m exp.reproduce \
    --dataset ASRU-test \
    --num-shards 8 \
    --shard-index "$s" \
    asr nbest --batch-size 16 &
  pids+=($!)
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
if [ "$fail" -ne 0 ]; then exit "$fail"; fi

# Step 2: CosyVoice2 READ Table 1 rescoring
pids=()
for s in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$s "$PY" -m exp.reproduce \
    --dataset ASRU-test \
    --num-shards 8 \
    --shard-index "$s" \
    read table1 &
  pids+=($!)
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"

