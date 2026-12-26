#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/table2_fifth_env.sh"
mode=$1
tag=$2
shift 2
mkdir -p "$FIFTH_RUN"/{base,prompt,hyp,score,report,logs,control,runtime}
exec >> "$FIFTH_RUN/logs/$tag.log" 2>&1
trap 'echo "exit=$? $(date -u)"' EXIT
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
case "$mode" in
  generate)
    unset PYTHONPATH
    python -Bu "$here/audit_fifth_generate.py" "$@"
    ;;
  score)
    if nvidia-smi --query-gpu=name --format=csv | grep -q '5090'; then
      export PYTHONPATH="$R/.torch-cu128:$PYTHONPATH"
    fi
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    "$PY" -Bu "$here/audit_fifth_score.py" "$@"
    ;;
  *) exit 2 ;;
esac
