#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ
WT="$ROOT/.worktrees/refine-audio-text-abstractions"
PY="$ROOT/.whisper312/bin/python"
PP="$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
LOGDIR="$ROOT/exp/runs/spgi-8x4090"
mkdir -p "$LOGDIR"

run_8() {
  local tag="$1"
  local workdir="$2"
  local mod="$3"
  shift 3
  local pids=()
  echo "=== [$(date '+%F %T')] START $tag ===" | tee -a "$LOGDIR/master.log"
  for s in 0 1 2 3 4 5 6 7; do
    (
      cd "$workdir"
      CUDA_VISIBLE_DEVICES="$s" \
      PYTHONPATH="$PP" \
      PYTHONDONTWRITEBYTECODE=1 \
      OMP_NUM_THREADS=4 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u -m "$mod" --dataset SPGI-val --num-shards 8 --shard-index "$s" "$@" \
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

# 1. Whisper large-v3 beam=60 nbest (bs=8)
run_8 "nbest" "$ROOT" "exp.reproduce" asr nbest --batch-size 8

# Symlink nbest into reflect-full/SPGI-val
mkdir -p "$ROOT/exp/results/reflect-full/SPGI-val"
for s in 0 1 2 3 4 5 6 7; do
  ln -sf "$ROOT/exp/results/predictions-selected/SPGI-val/nbest.${s}-of-8.jsonl" \
         "$ROOT/exp/results/reflect-full/SPGI-val/nbest.${s}-of-8.jsonl"
done

# 2. Whisper large-v3 top-1 (bs=16)
run_8 "large-v3" "$ROOT" "exp.reproduce" asr large-v3 --batch-size 16

# 3. Whisper medium top-1 (bs=16)
run_8 "medium" "$ROOT" "exp.reproduce" asr medium --batch-size 16

# 4. Qwen2.5-Omni-7B
run_8 "omni" "$ROOT" "exp.reproduce" asr omni

# 5. Table 1 READ (HyPoradise + 0.95)
run_8 "table1" "$ROOT" "exp.reproduce" read table1

# 6. Table 2 READ segment combination
run_8 "table2" "$ROOT" "exp.reproduce" read table2

# 7. REFLECT raw READ + Qwen2-0.5B context LM
run_8 "reflect-read" "$WT" "exp.reflect_full" read
run_8 "reflect-lm" "$WT" "exp.reflect_full" lm

echo "=== [$(date '+%F %T')] ALL SPGI-val STAGES COMPLETE ===" | tee -a "$LOGDIR/master.log"
