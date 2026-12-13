#!/usr/bin/env bash
set -u
OUT=/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/data/TALCS/download
BASE=https://hf-mirror.com/csukuangfj/tal_csasr/resolve/main/TAL_CSASR.tar.part
for p in at au; do
  f="$OUT/TAL_CSASR.tar.part$p"
  for attempt in 1 2 3 4 5 6 7 8; do
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    if [ "$sz" -eq 3221225472 ]; then
      echo "[$(date)] part$p already complete ($sz)"
      break
    fi
    echo "[$(date)] downloading part$p attempt $attempt (cur=$sz)"
    curl -L -C - --retry 5 --retry-delay 5 --connect-timeout 30 --max-time 1800 -o "$f" "${BASE}${p}"
    rc=$?
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    echo "[$(date)] part$p rc=$rc sz=$sz"
    if [ "$sz" -eq 3221225472 ]; then break; fi
    sleep 10
  done
done
echo "[$(date)] DONE_TALCS_TEST_PARTS"
