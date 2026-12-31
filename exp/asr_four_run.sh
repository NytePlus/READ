#!/bin/bash
set -euo pipefail
root=$1
out=$PWD/exp/results/asr4
model=$2
rank=$3
count=$4
batch=$5
shift 5
lock="$out/$model.$rank.running"
mkdir "$lock" || { echo "Check active shard or stale lock $lock" >&2; exit 1; }
trap 'rmdir "$lock"' EXIT
if [[ "${1:-}" == packed ]]; then out="$out/packs"; fi
exec >> "$out/$model.$rank.log" 2>&1
date
export PYTHONPATH="$PWD:$PWD/.cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="$out/numba-$rank" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if nvidia-smi --query-gpu=name --format=csv | grep -q 5090; then export PYTHONPATH="$root/.torch-cu128:$PYTHONPATH"; fi
py=$root/.whisper312/bin/python
if [[ "$model" == nemo ]]; then py=$root/.nemo312/bin/python; fi
"$py" -u -m exp.asr_four_score "$root" "$out" "$model" "$rank" "$count" "$batch" "$@"
date
