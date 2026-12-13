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
cd "$ROOT"
echo "[$(date '+%F %T')] shard=$SHARD START TALCS large-v3"
PYTHONPATH="$ROOT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice" "$PY_W" -m exp.reproduce --dataset TALCS-test --num-shards 8 --shard-index "$SHARD" asr large-v3 --batch-size 16
echo "[$(date '+%F %T')] shard=$SHARD START TALCS medium"
PYTHONPATH="$ROOT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice" "$PY_W" -m exp.reproduce --dataset TALCS-test --num-shards 8 --shard-index "$SHARD" asr medium --batch-size 16
echo "[$(date '+%F %T')] shard=$SHARD START TALCS nemo"
PYTHONPATH="$ROOT" "$PY_N" -m exp.reproduce --dataset TALCS-test --num-shards 8 --shard-index "$SHARD" asr nemo
echo "[$(date '+%F %T')] shard=$SHARD START TALCS omni"
PYTHONPATH="$ROOT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice" "$PY_W" -m exp.reproduce --dataset TALCS-test --num-shards 8 --shard-index "$SHARD" asr omni
cd "$WT"
export PYTHONPATH="$WT:$ROOT/.deps-cosyvoice:$ROOT/model/vendor/CosyVoice"
echo "[$(date '+%F %T')] shard=$SHARD START TALCS segments"
"$PY_W" -m exp.reflect_table2 --dataset TALCS-test --num-shards 8 --shard-index "$SHARD" segments
echo "[$(date '+%F %T')] shard=$SHARD START TALCS lm 0.5B"
"$PY_W" -m exp.reflect_table2 --dataset TALCS-test --num-shards 8 --shard-index "$SHARD" lm --lm-stage lm_qwen2_05b --max-context-utts 10
echo "[$(date '+%F %T')] shard=$SHARD START TALCS lm 7B"
"$PY_W" -m exp.reflect_table2 --dataset TALCS-test --num-shards 8 --shard-index "$SHARD" lm --qwen-dir "$ROOT/weights/Qwen2.5-7B" --lm-stage lm_qwen25_7b --max-context-utts 10
echo "[$(date '+%F %T')] shard=$SHARD DONE_TALCS8_ALL"
