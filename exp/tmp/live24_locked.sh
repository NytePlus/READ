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
# Lock alignment on the independent snapshot, repeat the original gate for all four.
keys=(fresh4/number filtered4/number enhanced4/number enhancedStrict4/number)
"$PY" -Bu "$here/audit_live24_score.py" "$live/$tag" "${keys[@]}"
cd "$FIFTH"
export PYTHONPATH="$FIFTH:$FIFTH/exp/tmp:$PYTHONPATH"
"$PY" -Bu "$here/audit_live24_locked.py" "$tag" "$R/weights/Qwen2.5-7B" "${1:-rdlive24v}"
