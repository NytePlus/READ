# Audit overlap of AISHELL-1 IDs, transcripts and waveforms with the local AISHELL-2 iOS release.
# Set | matching IDs | matching references | median log-energy correlation
# Dev | 14324 | 14145 | 0.938
# Test | 7174 | 6926 | 0.940
import json
import sys
import random
from pathlib import Path
import soundfile as sf
import numpy as np

q = Path("exp/results/nemo-aishell")
d = Path(sys.argv[1]) / "iOS/data"
t = {}
for line in (d / "trans.txt").open():
    parts = line.split()
    if parts and parts[0].startswith("IC"):
        t[parts[0]] = "".join(parts[1:])
for ds in ["test", "dev"]:
    rows = list(map(json.loads, (q / f"{ds}.jsonl").open()))
    ids = ["IC" + r["id"].split("S")[-1] for r in rows]
    ix = [i for i, key in enumerate(ids) if key in t]
    print(
        ds,
        len(rows),
        len(ix),
        sum(rows[i]["text"] == t[ids[i]] for i in ix),
        flush=True,
    )
    results = []

    def env(a):
        a = a[: len(a) // 320 * 320].reshape(-1, 320)
        return np.log(np.mean(a**2, axis=1) + 1e-9)

    def corr(a, b):
        n = min(len(a), len(b))
        return max(
            np.corrcoef(a[10 : n - 10], b[10 + k : n - 10 + k])[0, 1]
            for k in range(-10, 11)
        )

    previous = None
    for i in random.Random(42).sample(ix, min(100, len(ix))):
        key = ids[i]
        p = d / "wav" / key[1:6] / (key + ".wav")
        a, sr = sf.read(rows[i]["audio"])
        b, sr2 = sf.read(p)
        assert sr == sr2
        ea, eb = env(a), env(b)
        if previous is not None:
            results.append([corr(ea, eb), corr(ea, previous)])
        previous = eb
    print(ds, np.percentile(results, [10, 50, 90], axis=0), flush=True)
