#!/usr/bin/env bash
set -euo pipefail
unset GUXIAOYU_AISPEECH_AIP_KEY
here=$(cd "$(dirname "$0")" && pwd)
source "$here/table2_fifth_env.sh"
export FIFTH_FORMAT=D FIFTH_RUN="$FIFTH_RUN/verify24"
export PYTHONPATH="$R/.torch-cu128:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec >>"$FIFTH_RUN/$1.log" 2>&1
shift
trap 'echo "exit=$? $(date -u)"' EXIT
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" -Bu "$here/audit_verify24_score.py" "$@"
