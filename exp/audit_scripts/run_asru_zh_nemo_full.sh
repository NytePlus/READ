#!/usr/bin/env bash
set -euo pipefail
ROOT=/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ
WT="$ROOT/.worktrees/audit-notion-discrepancies"
cd "$ROOT"
python3 -u "$WT/exp/audit_scripts/dl_zh_nemo_parallel.py"
docker run --rm --gpus "device=0" --user "$(id -u):$(id -g)" \
  -v "$PWD:/workspace/READ" \
  -v "/mnt/gpfs_dataset_hdd/sjtu/data/asr/rawdata:/mnt/gpfs_dataset_hdd/sjtu/data/asr/rawdata:ro" \
  -w /workspace/READ -e PYTHONUNBUFFERED=1 -e PYTHONPATH=/workspace/READ \
  -e NUMBA_CACHE_DIR=/tmp/read-numba -e MPLCONFIGDIR=/tmp/read-matplotlib \
  read-repro-nemo:local python .worktrees/audit-notion-discrepancies/exp/audit_scripts/exp4b_asru_zh_nemo.py
PYTHONPATH=".:.deps-cosyvoice" .whisper312/bin/python -u - << "PYEOF2"
import json
from pathlib import Path
from eval.wer import wer
zh_rows = [json.loads(l) for l in open(".worktrees/audit-notion-discrepancies/exp/audit_results/exp4b_asru_zh_nemo_500.jsonl")]
ids = {r["id"] for r in zh_rows}
en_rows = {}
for f in sorted(Path("exp/results/predictions-selected/ASRU-test").glob("nemo.*.jsonl")):
    for line in f.open():
        if line.endswith("\n"):
            r = json.loads(line)
            if r["id"] in ids:
                en_rows[r["id"]] = r
mer_zh = wer(((r["reference"], r["texts"][0]) for r in zh_rows), language="zh-en")
mer_en = wer(((en_rows[r["id"]]["reference"], en_rows[r["id"]]["texts"][0]) for r in zh_rows), language="zh-en")
print(f"=== PAIRED ASRU-test (n={len(zh_rows)}, seed=42) ===", flush=True)
print(f"  stt_en_fastconformer_transducer_large : MER = {mer_en}%", flush=True)
print(f"  stt_zh_conformer_transducer_large     : MER = {mer_zh}%", flush=True)
for r in zh_rows[:5]:
    rid, ref, hyp = r["id"], r["reference"], r["texts"][0]
    print(f"  {rid}: REF={ref!r} | ZH_NEMO={hyp!r}", flush=True)
PYEOF2
