#!/usr/bin/env bash
set -euo pipefail
ROOT="/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ"
WT="$ROOT/.worktrees/refine-audio-text-abstractions"
PY="$ROOT/.whisper312/bin/python"
export PYTHONPATH="$WT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

cd "$WT"
DATASETS=(
  --dataset LS-dev-clean
  --dataset LS-dev-other
  --dataset TEDLIUM3-dev
  --dataset LS-clean
  --dataset LS-other
  --dataset TEDLIUM3-test
  --dataset SWBD-test
  --dataset SPGI-val
)

pids=()
for s in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$s "$PY" -m exp.reflect_full \
    "${DATASETS[@]}" \
    --num-shards 8 \
    --shard-index "$s" \
    lm --no-context &
  pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
if [ "$fail" -ne 0 ]; then
  exit "$fail"
fi
"$PY" -m exp.reflect_full ablate-context
