#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p exp/runs exp/results
run_dir=${READ_RUN_DIR:-exp/results/predictions-selected}
report_path=${READ_REPORT_PATH:-exp/results/READ-selected.md}
export READ_UID=${READ_UID:-$(id -u)}
export READ_GID=${READ_GID:-$(id -g)}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTHONDONTWRITEBYTECODE=1

run_stage() {
    local backend=$1
    shift
    local -a report_args=()
    if [[ ${1-} == report ]]; then
        report_args=(--output "$report_path")
    fi
    if [[ ${READ_RUNTIME:-docker} != cluster ]] ||
        { [[ $backend == nemo ]] && docker image inspect read-repro-nemo:local >/dev/null 2>&1; }
    then
        local -a gpu_args=()
        if [[ ${1-} != report && ( ${1-} != --device || ${2-} != cpu ) ]]; then
            gpu_args=(--gpus "device=${READ_GPU:-1}")
        fi
        docker run --rm "${gpu_args[@]}" \
            --user "$READ_UID:$READ_GID" \
            --volume "$PWD:/workspace/READ" \
            --volume "/mnt/gpfs_dataset_hdd/sjtu/data/asr/rawdata:/mnt/gpfs_dataset_hdd/sjtu/data/asr/rawdata:ro" \
            --workdir /workspace/READ \
            --env PYTHONPATH=/workspace/READ/model/vendor/CosyVoice \
            --env HF_HOME=/workspace/READ/.cache/huggingface \
            --env "HF_ENDPOINT=${READ_HF_ENDPOINT:-https://hf-mirror.com}" \
            --env HF_HUB_DISABLE_XET=1 \
            --env NUMBA_CACHE_DIR=/tmp/read-numba \
            --env MPLCONFIGDIR=/tmp/read-matplotlib \
            --env "OMP_NUM_THREADS=${READ_THREADS:-2}" \
            "read-repro-$backend:local" python -m exp.reproduce --run-dir "$run_dir" "$@" "${report_args[@]}"
    else
        local python_bin=${READ_PYTHON:-.whisper312/bin/python}
        if [[ $backend == nemo ]]; then
            python_bin=${READ_NEMO_PYTHON:-.nemo312/bin/python}
        fi
        if [[ ${*: -2} == "asr omni" ]]; then
            python_bin=${READ_OMNI_PYTHON:-$python_bin}
        fi
        CUDA_VISIBLE_DEVICES="${READ_GPU:-1}" \
            PYTHONPATH=".:model/vendor/CosyVoice:${READ_CORE_DEPS:-.deps-cosyvoice}${PYTHONPATH:+:$PYTHONPATH}" \
            "$python_bin" -u -m exp.reproduce --run-dir "$run_dir" "$@" "${report_args[@]}"
    fi
}

check_stage() {
    local stage=$1 manifest dataset output expected actual
    for manifest in data/LS-clean.jsonl data/LS-other.jsonl data/TEDLIUM3-test.jsonl; do
        dataset=${manifest##*/}
        expected=$(wc -l <"$manifest")
        actual=0
        for output in "$run_dir/${dataset%.jsonl}/$stage".*.jsonl; do
            if [[ -f $output ]]; then actual=$((actual + $(wc -l <"$output"))); fi
        done
        if (( actual != expected )); then
            printf '%s has %s of %s entries in %s\n' "$stage" "$actual" "$expected" "$dataset" >&2
            return 1
        fi
    done
}

wait_for_artifacts() {
    local deadline=$((SECONDS + ${READ_WEIGHTS_WAIT_SECONDS:-14400}))
    local file
    for file in "$@"; do
        if [[ ! -s $file ]]; then printf 'Waiting for %s\n' "$file"; fi
        while [[ ! -s $file ]]; do
            if (( SECONDS >= deadline )); then
                printf 'Missing required artifact %s\n' "$file" >&2
                return 1
            fi
            sleep 30
        done
    done
}

run_nemo() (
    flock 9
    if check_stage nemo 2>/dev/null; then exit 0; fi
    wait_for_artifacts weights/nemo/stt_en_fastconformer_transducer_large.nemo
    run_stage nemo --device "${READ_NEMO_DEVICE:-cuda}" asr nemo
    check_stage nemo
) 9>exp/runs/nemo.lock

run_omni() (
    flock 9
    if check_stage omni 2>/dev/null; then exit 0; fi
    local -a weights=()
    local index
    for index in 1 2 3 4 5; do
        weights+=("weights/qwen-omni-7b/model-0000$index-of-00005.safetensors")
    done
    wait_for_artifacts "${weights[@]}"
    shard_count=${READ_OMNI_SHARDS:-1}
    if [[ ! $shard_count =~ ^[1-9][0-9]*$ ]]; then
        printf 'READ_OMNI_SHARDS must be a positive integer.\n' >&2
        exit 2
    fi
    for file in "$run_dir"/*/omni.*-of-*.jsonl; do
        if [[ -f $file && $file != *"-of-$shard_count.jsonl" ]]; then
            printf 'The Omni output uses a different shard count: %s\n' "$file" >&2
            exit 2
        fi
    done
    pids=()
    for ((shard=0; shard < shard_count; shard++)); do
        run_stage core --device "${READ_OMNI_DEVICE:-cuda}" --num-shards "$shard_count" \
            --shard-index "$shard" asr omni &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then failed=1; fi
    done
    if (( failed )); then exit 1; fi
    check_stage omni
) 9>exp/runs/omni.lock

stage=${1:-all}
case "$stage" in
    all|table1)
        wait_for_artifacts weights/whisper/large-v3.pt weights/CosyVoice2-0.5B/llm.pt
        run_stage core asr nbest
        check_stage nbest
        run_stage core read table1
        check_stage table1
        run_stage core report
        ;;
    table2|nemo|omni|report)
        ;;
    *)
        printf 'Usage: %s [all|table1|table2|nemo|omni|report]\n' "$0" >&2
        exit 2
        ;;
esac
if [[ $stage == all || $stage == table2 ]]; then
    wait_for_artifacts weights/whisper/large-v3.pt
    run_stage core asr large-v3
    check_stage large-v3
    run_stage core report
    wait_for_artifacts weights/whisper/medium.pt
    run_stage core asr medium
    check_stage medium
    run_stage core report
    run_nemo
    run_stage core report
    run_omni
    run_stage core report
    run_stage core read table2
    check_stage table2
    run_stage core report
elif [[ $stage == nemo ]]; then
    run_nemo
    run_stage core report
elif [[ $stage == omni ]]; then
    run_omni
    run_stage core report
elif [[ $stage == report ]]; then
    run_stage core report
fi
