#!/usr/bin/env bash
set -euo pipefail
umask 077
unset GUXIAOYU_AISPEECH_AIP_KEY
here=$(cd "$(dirname "$0")" && pwd)
source "$here/table2_fifth_env.sh"
export FULL05="$FIFTH_RUN/full05"
exec >>"$FULL05/log/$1.log" 2>&1
trap 'echo "exit=$? $(date -u)"' EXIT
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$FIFTH"
export PYTHONPATH="$FIFTH:$here:$R/.torch-cu128:$FIFTH_RUN/verify24/testdeps:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" -Bu "$here/audit_full05_cross.py"
