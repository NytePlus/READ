#!/usr/bin/env python3
import concurrent.futures, os, re, subprocess, sys, urllib.request
from pathlib import Path

BASE = "https://hf-mirror.com/csukuangfj/tal_csasr/resolve/main/TAL_CSASR.tar.part"
PARTS = [chr(ord("a") + i // 26) + chr(ord("a") + i % 26) for i in range(22)]
OUT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/data/TALCS/download")
OUT.mkdir(parents=True, exist_ok=True)

def probe(suffix):
    url = BASE + suffix
    req = urllib.request.Request(url, headers={"Range": "bytes=0-131071", "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = r.read()
        names = re.findall(rb"TAL_CSASR/[A-Za-z0-9_./-]+", data)
        uniq = []
        for n in names:
            s = n.decode("utf-8", "ignore")
            if s not in uniq:
                uniq.append(s)
            if len(uniq) >= 3:
                break
        return suffix, len(data), uniq
    except Exception as e:
        return suffix, -1, [str(e)]

print("=== Probing 22 parts ===", flush=True)
results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for res in ex.map(probe, PARTS):
        print(res, flush=True)
        results.append(res)

# Identify parts overlapping test_set (or fall back to all parts if test_set not explicitly seen)
test_indices = [i for i, (_, _, names) in enumerate(results) if any("test_set" in n for n in names)]
if test_indices:
    lo = max(0, min(test_indices) - 1)
    hi = min(len(PARTS) - 1, max(test_indices) + 1)
    target_parts = PARTS[lo : hi + 1]
    print(f"=== Found test_set around indices {test_indices}; downloading parts {target_parts} ===", flush=True)
else:
    target_parts = PARTS
    print("=== test_set not spotted in headers; downloading all 22 parts ===", flush=True)

for suffix in target_parts:
    url = BASE + suffix
    dest = OUT / f"TAL_CSASR.tar.part{suffix}"
    print(f"[download] {dest.name} <- {url}", flush=True)
    rc = subprocess.run(["curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "5", "-sS", "-o", str(dest), url]).returncode
    print(f"[download] {dest.name} rc={rc} size={dest.stat().st_size if dest.exists() else 0}", flush=True)
print("=== TALCS download finished ===", flush=True)
