"""Multi-connection HTTP Range downloader for stt_zh_conformer_transducer_large.nemo with SHA256 check."""
import hashlib, os, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://hf-mirror.com/nvidia/stt_zh_conformer_transducer_large/resolve/main/stt_zh_conformer_transducer_large.nemo"
TOTAL = 516833280
EXPECTED_SHA = "1d72b0941b34c3a2f600d9ab0d25bb05db0a450620736930e27f044156b9c9dd"
DEST = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/weights/nemo/stt_zh_conformer_transducer_large.nemo")
PART_DIR = Path("/tmp/zh_nemo_parts")
PART_DIR.mkdir(parents=True, exist_ok=True)

CHUNK = 8 * 1024 * 1024  # 8MB chunks -> 62 chunks
ranges = [(i, i * CHUNK, min(TOTAL - 1, (i + 1) * CHUNK - 1)) for i in range((TOTAL + CHUNK - 1) // CHUNK)]

def fetch(item):
    idx, s, e = item
    pf = PART_DIR / f"part_{idx:03d}"
    need = e - s + 1
    if pf.is_file() and pf.stat().st_size == need:
        return idx
    for attempt in range(5):
        rc = subprocess.call(
            ["curl", "-fsSL", "--max-time", "120", "-r", f"{s}-{e}", "-o", str(pf), URL],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if rc == 0 and pf.is_file() and pf.stat().st_size == need:
            return idx
    raise RuntimeError(f"Failed chunk {idx} ({s}-{e})")

print(f"Downloading {len(ranges)} chunks with 24 workers...", flush=True)
done = 0
with ThreadPoolExecutor(max_workers=24) as ex:
    for idx in ex.map(fetch, ranges):
        done += 1
        if done % 10 == 0 or done == len(ranges):
            print(f"  chunks: {done}/{len(ranges)}", flush=True)

tmp_dest = DEST.with_suffix(".nemo.new")
h = hashlib.sha256()
with tmp_dest.open("wb") as out:
    for idx, _, _ in ranges:
        data = (PART_DIR / f"part_{idx:03d}").read_bytes()
        h.update(data)
        out.write(data)
sha = h.hexdigest()
print(f"Assembled SHA256={sha}", flush=True)
if sha != EXPECTED_SHA:
    raise RuntimeError(f"SHA mismatch: {sha} != {EXPECTED_SHA}")
tmp_dest.replace(DEST)
print("SHA256 VERIFIED OK!", flush=True)
