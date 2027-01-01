#!/usr/bin/env bash
set -euo pipefail
umask 077
unset GUXIAOYU_AISPEECH_AIP_KEY
here=$(cd "$(dirname "$0")" && pwd)
source "$here/table2_fifth_env.sh"
export FULL05="$FIFTH_RUN/full05"
tag=$1
shift
exec >>"$FULL05/log/$tag.log" 2>&1
trap 'echo "exit=$? $(date -u)"' EXIT
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$R/.torch-cu128:$PYTHONPATH"
run="$here/audit_full05_controls.py"
with_fifth() (
    cd "$FIFTH"
    export PYTHONPATH="$FIFTH:$here:$FIFTH_RUN/verify24/testdeps:$PYTHONPATH"
    "$PY" -Bu "$run" "$@"
)
with_fifth project "$@"
"$PY" -Bu "$run" align "$@"
with_fifth rescore "$@"
