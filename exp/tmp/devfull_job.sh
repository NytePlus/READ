#!/usr/bin/env bash
set -euo pipefail
umask 077
unset GUXIAOYU_AISPEECH_AIP_KEY
here=$(cd "$(dirname "$0")" && pwd)
source "$here/table2_fifth_env.sh"
export FULL05="$FIFTH_RUN/full05" DEVFULL="$FIFTH/exp/results/devfull6"
tag=$1
mode=$2
shift 2
exec >>"$DEVFULL/log/$tag.log" 2>&1
trap 'echo "exit=$? $(date -u)"' EXIT
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$R/.torch-cu128:$PYTHONPATH"
use_pr6() {
    cd "$FIFTH"
    export PYTHONPATH="$FIFTH:$here:$FULL05/../verify24/testdeps:$PYTHONPATH"
}
case "$mode" in
    repeat25|cross|history)
        case "${1:-ddgs}" in
            ddgs|oldplan) DEVFULL="$DEVFULL/${1:-ddgs}"; export DEVFULL_SEARCH=ddgs ;;
            searxng) export DEVFULL_SEARCH=searxng ;;
            *) echo "Expected ddgs, oldplan or searxng"; exit 2 ;;
        esac
        ;;
esac
case "$mode" in
    repeat25)
        export FIFTH_FORMAT=D FIFTH_RUN="$FIFTH_RUN/verify24" DEVFULL="$DEVFULL/repeat25"
        "$PY" -Bu "$here/audit_devfull_repeat_score.py" read
        use_pr6
        "$PY" -Bu "$here/audit_devfull_repeat_score.py" bayes
        ;;
    cross|history)
        export FIFTH_FORMAT=D FIFTH_RUN="$FIFTH_RUN/verify24" DEVFULL="$DEVFULL/repeat25"
        use_pr6
        "$PY" -Bu "$here/audit_devfull_repeat_score.py" "$mode"
        ;;
    rank10)
        use_pr6
        export FIFTH_FORMAT=D FIFTH_RUN="$FIFTH_RUN/verify24" DEVFULL_SEARCH=ddgs
        root="$DEVFULL"
        for plan in ddgs oldplan; do
            export DEVFULL="$root/$plan/repeat25"
            for stage in prepare score evaluate render; do
                "$PY" -Bu "$here/audit_devfull_top10.py" "$stage"
            done
        done
        ;;
    read)
        FULL05="$DEVFULL" "$PY" -Bu "$here/audit_full05_read.py" "$@"
        ;;
    score)
        use_pr6
        "$PY" -Bu "$here/audit_devfull_score.py" "$@"
        ;;
    *) exit 2 ;;
esac
