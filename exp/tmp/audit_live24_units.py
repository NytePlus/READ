# 实验目的：只用三份原四路输出的帧数与词数估计统一量纲，排除目标录音，避免逐词拟合权重。
# Input | reference words | per-system coefficients | excluded current utterances
# ASR   | 0               | 0                       | 24 + same chapter or call
"""Preliminary scale check only. Acoustic frames per ASR unit, pooled across full corpora."""

import json
from collections import Counter

from audit_fifth_base import RUN, PARAMS, wer
from audit_short24 import cohort, SIZES


def group(uid):
    return uid.rsplit("-", 1)[0]


def calibrate():
    items = cohort()
    corpora = {}
    for ds in SIZES:
        blocked = {group(e["q"]["id"]) for e in items if e["ds"] == ds}
        counts = Counter()
        with (RUN.parent / "base" / (ds + ".jsonl")).open() as f:
            for obj in map(json.loads, f):
                if group(obj["id"]) in blocked:
                    counts["excluded"] += 1
                    continue
                n = sum(w != "." for w in wer(obj["hyp"], "en"))
                if n and obj["segments"]:
                    counts["utterances"] += 1
                    counts["frames"] += obj["segments"][-1]["end"]
                    counts["asr_words"] += n
        assert counts["excluded"] >= SIZES[ds]
        corpora[ds] = counts
    total = sum(corpora.values(), Counter())
    ratio = total["frames"] / total["asr_words"]
    return dict(corpora=corpora, total=total, frames_per_word=ratio, equivalent_weight=PARAMS[0] * ratio)


if __name__ == "__main__":
    data = calibrate()
    print(json.dumps(data, indent=2), flush=True)
    (RUN.parent / "live24/units.json").write_text(json.dumps(data, indent=2) + "\n")
