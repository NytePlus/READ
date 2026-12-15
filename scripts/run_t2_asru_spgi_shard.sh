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
echo "[$(date '+%F %T')] shard=$SHARD START lm 0.5B ASRU-test"
"$PY_W" -m exp.reflect_table2 --dataset ASRU-test --num-shards 4 --shard-index "$SHARD" lm --lm-stage lm_qwen2_05b --max-context-utts 10
echo "[$(date '+%F %T')] shard=$SHARD START lm 7B ASRU-test"
"$PY_W" -m exp.reflect_table2 --dataset ASRU-test --num-shards 4 --shard-index "$SHARD" lm --qwen-dir "$ROOT/weights/Qwen2.5-7B" --lm-stage lm_qwen25_7b --max-context-utts 10
echo "[$(date '+%F %T')] shard=$SHARD START segments SPGI-val"
"$PY_W" -m exp.reflect_table2 --dataset SPGI-val --num-shards 4 --shard-index "$SHARD" segments
echo "[$(date '+%F %T')] shard=$SHARD START lm 0.5B SPGI-val"
"$PY_W" -m exp.reflect_table2 --dataset SPGI-val --num-shards 4 --shard-index "$SHARD" lm --lm-stage lm_qwen2_05b --max-context-utts 10
echo "[$(date '+%F %T')] shard=$SHARD START lm 7B SPGI-val"
"$PY_W" -m exp.reflect_table2 --dataset SPGI-val --num-shards 4 --shard-index "$SHARD" lm --qwen-dir "$ROOT/weights/Qwen2.5-7B" --lm-stage lm_qwen25_7b --max-context-utts 10
echo "[$(date '+%F %T')] shard=$SHARD DONE_ASRU_SPGI"
