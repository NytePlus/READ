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
key="$1"
folder="$live/$key/score"
test -s "$folder/SPGI-val.jsonl"
for size in large small; do
    "$PY" -Bu "$here/audit_live24_prior.py" "$live/$tag-$size.jsonl" "$size" --folder "$folder" --extra
done
# Independently rescore through the public CLI, on the same GPU as the experiment.
(
    cd "$FIFTH"
    export PYTHONPATH="$FIFTH:$FIFTH/exp/tmp:$PYTHONPATH"
    "$PY" -Bu "$here/audit_live24_entry.py" "$key" "$tag-entry" "$tag-large" --model "$R/weights/Qwen2.5-7B"
)
"$PY" -Bu "$here/audit_live24_acoustic.py" "$live/$tag-ac.jsonl" --folder "$folder"
