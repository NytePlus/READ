#!/usr/bin/env bash
set -euo pipefail
umask 077
unset GUXIAOYU_AISPEECH_AIP_KEY
here=$(cd "$(dirname "$0")" && pwd)
source "$here/table2_fifth_env.sh"
export FULL05="$FIFTH_RUN/full05"
tag=$1
mode=$2
shift 2
exec >>"$FULL05/log/$tag.log" 2>&1
trap 'echo "exit=$? $(date -u)"' EXIT
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$R/.torch-cu128:$PYTHONPATH"
case "$mode" in
    read) "$PY" -Bu "$here/audit_full05_read.py" "$@" ;;
    score|verify|replay)
        cd "$FIFTH"
        export PYTHONPATH="$FIFTH:$here:$FIFTH_RUN/verify24/testdeps:$PYTHONPATH"
        "$PY" -Bu "$here/audit_full05_$mode.py" "$@"
        ;;
    *) exit 2 ;;
esac
