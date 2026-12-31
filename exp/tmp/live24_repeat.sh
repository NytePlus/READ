#!/usr/bin/env bash
set -euo pipefail
umask 077
unset GUXIAOYU_AISPEECH_AIP_KEY
here=$(cd "$(dirname "$0")" && pwd)
source "$here/table2_fifth_env.sh"
live="$FIFTH_RUN/live24"
export FIFTH_FORMAT=D FIFTH_RUN="$FIFTH_RUN/verify24"
export PYTHONPATH="$R/.torch-cu128:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1
shift
exec >>"$live/$tag.log" 2>&1
trap 'echo "exit=$? $(date -u)"' EXIT
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" -Bu "$here/audit_live24_score.py" "$live/$tag" "$1/number"
"$PY" -Bu "$here/audit_live24_prior.py" "$live/$tag-large.jsonl" large \
    --folder "$live/$tag/$1/number/score" --snapshot "$live/$1"
