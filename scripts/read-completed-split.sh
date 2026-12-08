#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
split=$1
table=$2
shift 2
expected=$(wc -l < "data/$split.jsonl")
directory="exp/results/predictions/$split"

has_full_input() {
    local stage file count
    for stage in "$@"; do
        count=0
        for file in "$directory/$stage".*.jsonl; do
            if [[ -f "$file" ]]; then count=$((count + $(wc -l < "$file"))); fi
        done
        if (( count != expected )); then return 1; fi
    done
}

until has_full_input "$@"; do sleep 60; done

export PYTHONPATH=.:model/vendor/CosyVoice:.deps-cosyvoice
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=3
flock exp/runs/read-split-gpu3.lock bash -c '
    set -e
    .whisper312/bin/python -u -m exp.reproduce --dataset "$1" read "$2"
    .whisper312/bin/python -u -m exp.reproduce report
' _ "$split" "$table"
