#!/usr/bin/env bash
# Reproduce the fixed-candidate Table 2 audit and optionally compare a clean rerun against the released aggregates.
# Test sets  Utterances  Reference units  Report pages
# 4          36711       644818           8
set -euo pipefail
work=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=${READ_ROOT:-$(cd "$work/../.." && pwd)}
python_bin=${PYTHON_BIN:-"$root/.whisper312/bin/python"}
export PYTHONPATH="$work:$work/.cache${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$work"
case "${1:---verify}" in
  --render) exec "$python_bin" -m exp.tmp.audit_rescore_render ;;
  --tables) exec "$python_bin" -m exp.tmp.audit_rescore_tables ;;
  --synthetic) exec "$python_bin" -m exp.tmp.audit_rescore_check --synthetic ;;
  --verify|--verify-data)
    mkdir -p exp/results/rescore-risk
    stage=$(mktemp -d "$work/exp/results/rescore-risk/repeat.XXXXXXXX")
    printf 'Replaying under %s\n' "$stage"
    cd "$stage"
    mkdir -p exp/results docs/rescore-risk
    ln -s "$work/exp/results/asr4" exp/results/asr4
    ln -s "$work/exp/results/klgate" exp/results/klgate
    cp "$work/docs/rescore-risk/README.md" docs/rescore-risk/
    ;;
  --refresh) ;;
  *) echo "Use --verify, --verify-data, --refresh, --render, --tables or --synthetic" >&2; exit 2 ;;
esac
for step in data geo class evidence sources eval refit transfer stability diagnostics isolate balance value check contrasts repetition publish tables render; do
    if [[ "$step" == tables && "${1:-}" == --verify-data ]]; then break; fi
    printf '\n===== %s =====\n' "$step"
    args=()
    case "$step" in
        data|class|sources|repetition) args=("$root") ;;
    esac
    "$python_bin" -u -m "exp.tmp.audit_rescore_$step" "${args[@]}"
done
if [[ "${1:---verify}" == --verify* ]]; then
    files=(results.json metrics.csv)
    if [[ "${1:---verify}" == --verify ]]; then files+=(headroom.svg lambda.svg domain.svg report.html); fi
    for file in "${files[@]}"; do
        cmp "$work/docs/rescore-risk/$file" "docs/rescore-risk/$file"
        printf 'Verified %s\n' "$file"
    done
fi
