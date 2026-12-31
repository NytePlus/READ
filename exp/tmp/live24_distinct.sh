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
keys=()
for snapshot in "$@"; do
    keys+=("$snapshot/number")
done
"$PY" -Bu "$here/audit_live24_score.py" "$live/$tag" "${keys[@]}"
# One model load for both independent snapshots. Only the shared prior is needed.
PYTHONPATH="$here:$PYTHONPATH" "$PY" -Bu - "$tag" "$@" <<'PY'
import sys
from audit_live24_prior import LIVE,MODELS,Prior,main
tag=sys.argv[1]
model=Prior(MODELS["large"])
for snapshot in sys.argv[2:]:
    folder=LIVE/tag/snapshot/"number"/"score"
    main(LIVE/(tag+"-"+snapshot+".jsonl"),"large",folder,False,LIVE/snapshot,model=model,only="related")
PY
