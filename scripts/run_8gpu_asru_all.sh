#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ
PY="$ROOT/.whisper312/bin/python"
PP="$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
LOGDIR="$ROOT/exp/runs/asru-8x4090"
mkdir -p "$LOGDIR"

run_8() {
  local tag="$1"
  shift
  local pids=()
  echo "=== [$(date '+%F %T')] START $tag ===" | tee -a "$LOGDIR/master.log"
  for s in 0 1 2 3 4 5 6 7; do
    (
      cd "$ROOT"
      CUDA_VISIBLE_DEVICES="$s" \
      PYTHONPATH="$PP" \
      PYTHONDONTWRITEBYTECODE=1 \
      OMP_NUM_THREADS=4 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u -m exp.reproduce --dataset ASRU-test --num-shards 8 --shard-index "$s" "$@" \
      > "$LOGDIR/${tag}.s${s}.log" 2>&1
    ) &
    pids+=("$!")
  done
  local fail=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then fail=1; fi
  done
  if (( fail )); then
    echo "=== [$(date '+%F %T')] FAILED $tag ===" | tee -a "$LOGDIR/master.log"
    exit 1
  fi
  echo "=== [$(date '+%F %T')] DONE $tag ===" | tee -a "$LOGDIR/master.log"
}

# ASRU-test (16,152 utterances; nemo already 100% complete!)
run_8 "nbest" asr nbest --batch-size 8
run_8 "large-v3" asr large-v3 --batch-size 16
run_8 "medium" asr medium --batch-size 16
run_8 "omni" asr omni
run_8 "table1" read table1
run_8 "table2" read table2

echo "=== [$(date '+%F %T')] ALL ASRU-test STAGES COMPLETE ===" | tee -a "$LOGDIR/master.log"
