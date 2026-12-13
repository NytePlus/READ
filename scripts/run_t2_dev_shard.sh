#!/usr/bin/env bash
set -euo pipefail
SHARD="$1"
ROOT=/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ
WT=$ROOT/.worktrees/refine-audio-text-abstractions
PY_W=$ROOT/.whisper312/bin/python
PY_N=$ROOT/.nemo312/bin/python
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$WT"
DS="--dataset LS-dev-clean --dataset LS-dev-other --dataset TEDLIUM3-dev"
echo "[$(date '+%F %T')] shard=$SHARD START nemo"
PYTHONPATH="$WT" "$PY_N" -m exp.reflect_table2 $DS --num-shards 4 --shard-index "$SHARD" asr --system nemo --batch-size 1
export PYTHONPATH="$WT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
echo "[$(date '+%F %T')] shard=$SHARD START omni"
"$PY_W" -m exp.reflect_table2 $DS --num-shards 4 --shard-index "$SHARD" asr --system omni --batch-size 1
echo "[$(date '+%F %T')] shard=$SHARD START segments"
"$PY_W" -m exp.reflect_table2 $DS --num-shards 4 --shard-index "$SHARD" segments
echo "[$(date '+%F %T')] shard=$SHARD START lm 0.5B"
"$PY_W" -m exp.reflect_table2 $DS --num-shards 4 --shard-index "$SHARD" lm --qwen-dir "$ROOT/weights/Qwen2-0.5B" --lm-stage lm_qwen2_05b
echo "[$(date '+%F %T')] shard=$SHARD START lm 7B"
"$PY_W" -m exp.reflect_table2 $DS --num-shards 4 --shard-index "$SHARD" lm --qwen-dir "$ROOT/weights/Qwen2.5-7B" --lm-stage lm_qwen25_7b
echo "[$(date '+%F %T')] shard=$SHARD DONE_ALL_DEV"
