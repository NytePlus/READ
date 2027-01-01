# Compare cached NeMo rankings to native transcripts, English retention and best-edit targets.
# Split | native agreement | best-hit rate | uniform expectation
# ASRU 98.46% 9.96% 44.09%
# TALCS 97.85% 4.63% 36.53%
import json
import re
import sys
import hashlib
from pathlib import Path
from collections import Counter
from utils.normalizer import wer
import numpy as np

root = Path(sys.argv[1])
d = Path("exp/results/asr4")
x = root / ".worktrees/table2-extend-context/exp/results/table2-extension"


def words(t):
    return Counter(re.findall("[a-z]+", t.lower()))


for ds in ("ASRU-test", "TALCS-test"):
    src = x / "language-routing/asru-zh" if ds == "ASRU-test" else x
    native = {
        i["id"]: i["texts"][0]
        for p in (src / "data" / ds).glob("nemo.*.jsonl")
        for i in map(json.loads, p.open())
    }
    refs = {
        i["id"]: i["text"]
        for i in map(json.loads, (root / "data" / f"{ds}.jsonl").open())
    }
    scores = {
        i["key"]: i["scores"]
        for p in d.glob(f"nemo.*.{ds}.jsonl")
        for i in map(json.loads, p.open())
    }
    stats = []
    for line in (d / f"{ds}.jsonl").open():
        r = json.loads(line)
        if len(r["texts"]) < 2:
            continue
        s = scores[hashlib.sha256(line.encode()).hexdigest()]
        e = np.array(r["errors"])
        k = np.argmax(s)
        t = r["texts"][k]
        ref = words(refs[r["id"]])
        hits = [sum((words(z) & ref).values()) for z in r["texts"]]
        stats.append(
            [
                wer(t, "zh-en") == wer(native[r["id"]], "zh-en"),
                e[k] == e.min(),
                (e == e.min()).mean(),
                sum(ref.values()),
                hits[k],
                max(hits),
                int(e[k] > e.min()),
                max(s) - np.partition(s, -2)[-2],
            ]
        )
    a = np.array(stats)
    print(ds, a.mean(0), a.sum(0), np.median(a[a[:, 6] > 0, 7]))
