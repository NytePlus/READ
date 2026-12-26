#!/usr/bin/env bash
# Reproduce the two pre-defined full runs from the shared Table 2 caches.
# Each vc invocation is a one-shot job. Run a stage only after its inputs are complete.
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
source "$dir/table2_fifth_env.sh"
out=$FIFTH_RUN
english=(LS-clean LS-other TEDLIUM3-test SWBD-Hub5)
mixed=(ASRU-test TALCS-test)
meetings=AliMeeting-test-near
all=("${english[@]}" "${mixed[@]}" SPGI-val "$meetings")
dev=(LS-dev-clean LS-dev-other ASRU-dev TALCS-dev)
run_py() {
    local bundle=$1 script=$2
    shift 2
    FIFTH_RUN="$out/$bundle" FIFTH_FORMAT="${bundle: -1}" "$PY" -Bu "$dir/audit_fifth_$script.py" "$@"
}
submit_fifth() {
    local bundle=$1 kind=$2 suffix=$3 name cmd
    shift 3
    name="t2-${bundle,,}-$kind-$suffix"
    printf -v cmd '%q ' env "R=$R" "W=$W" "E=$E" "X=$X" "PY=$PY" "FIFTH_LLM=$FIFTH_LLM" \
        "FIFTH_FORMAT=${bundle: -1}" "FIFTH_RUN=$out/$bundle" \
        bash "$dir/table2_fifth_job.sh" "$kind" "$name" "$@"
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        printf '%s\n' "$cmd"
        return
    fi
    vc submit -t pytorch -n 1 -p "${FIFTH_POOL:-pdgpu-5090}" -i "${FIFTH_IMAGE:?Set the cluster image}" \
        -j "$name" -g 1 -c 6 -m 32Gi --nopassenv --cmd "$cmd" | tee "$out/$bundle/logs/$name.submit"
}
prepare_fifth() {
    umask 077
    mkdir -p "$out"/{base,prompt}
    if [[ -e "$out/base/LS-clean.meta.json" ]]; then
        echo "Use a fresh FIFTH_RUN to prepare new inputs." >&2
        return 1
    fi
    "$PY" -Bu "$dir/audit_fifth_base.py" "${all[@]}"
    mkdir -p "$out"/{runA,runC,devA,devB,devC}/{logs,report}
    run_py devA dev prepare
    for d in devB devC; do ln -s ../devA/prompt "$out/$d/prompt"; done
    for d in runA runC; do
        ln -s ../base "$out/$d/base"
        ln -s ../prompt "$out/$d/prompt"
    done
}
case "${1:-}" in
    check)
        "$PY" -Bu "$dir/audit_fifth_checks.py"
        ;;
    prepare) prepare_fifth ;;
    dev)
        for d in devA devB devC; do submit_fifth "$d" generate dev "${dev[@]}"; done
        ;;
    dev-report)
        for d in devA devB devC; do run_py "$d" dev report; done
        ;;
    generate|score)
        [[ ${2:-} == A || ${2:-} == C ]] || { echo 'Expected A or C' >&2; exit 2; }
        d="run$2"
        options=()
        if [[ $1 == score && $2 == A && -d "$out/runC/score" ]]; then
            options+=(--peer "$out/runC")
        fi
        submit_fifth "$d" "$1" books "${options[@]}" "${english[@]}"
        submit_fifth "$d" "$1" mixed "${options[@]}" "${mixed[@]}" "$meetings"
        parts=2
        if [[ $1 == score ]]; then parts=6; fi
        for ((i=0; i<parts; i++)); do
            submit_fifth "$d" "$1" "sp$i" "${options[@]}" --parts "$parts" --rank "$i" SPGI-val
        done
        ;;
    report)
        for d in runC runA; do
            run_py "$d" report "${all[@]}"
            run_py "$d" targets
        done
        run_py runC effects
        "$PY" -Bu "$dir/audit_fifth_compare.py" "$out"
        ;;
    *) echo "usage: $0 {check|prepare|dev|dev-report|generate A|generate C|score C|score A|report}" >&2; exit 2 ;;
esac
