#!/usr/bin/env bash
set -eu
# The shared baseline worktree provides the exact four-way release and model runtime.
export FIFTH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export FIFTH_RUN="${FIFTH_RUN:-$FIFTH/exp/results/table2-fifth}"
export R="${R:-$(dirname "$(dirname "$FIFTH")")}"
export E="${E:-$R/.worktrees/table2-extend-context}"
export W="${W:-$R/.worktrees/table2-weighted-aligned}"
export X="${X:-$E/exp/results/table2-extension}"
export PY="${PY:-$R/.whisper312/bin/python}"
export FIFTH_LLM="${FIFTH_LLM:-$FIFTH/exp/results/table2-fifth/runtime/Meta-Llama-3-8B-Instruct}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false DO_NOT_TRACK=1
export HF_HOME=/tmp/fifth-hf
export PYTHONPATH="$E:$R/.deps-cosyvoice:$R/model/vendor/CosyVoice"
cd "$E"
