#!/usr/bin/env bash
# Reproduce the fixed-candidate Table 2 audit and optionally compare a clean rerun against the released aggregates.
# Test sets  Utterances  Reference units  Report pages
# 4          36711       644818           15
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
  --verify)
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
  *) echo "Use --verify, --refresh, --render, --tables or --synthetic" >&2; exit 2 ;;
esac
for step in data geo class evidence sources eval refit transfer stability diagnostics isolate balance value check publish tables render; do
    printf '\n===== %s =====\n' "$step"
    args=()
    case "$step" in
        data|class|sources) args=("$root") ;;
    esac
    "$python_bin" -u -m "exp.tmp.audit_rescore_$step" "${args[@]}"
done
if [[ "${1:---verify}" == '--verify' ]]; then
    for file in results.json metrics.csv headroom.svg lambda.svg domain.svg report.html; do
        cmp "$work/docs/rescore-risk/$file" "docs/rescore-risk/$file"
        printf 'Verified %s\n' "$file"
    done
fi
