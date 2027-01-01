# 实验目的：在无标签的同一批音频上逐值核对正式入口和全量上下文对照脚本。
# Context cap | weight | aligned paths
#         160 |    2.5 | 5
"""Cross-check a deterministic, ID-independent sample through the public scoring CLI."""

import json
import os
import sys
import time
from itertools import islice
from pathlib import Path

from audit_full05_draft import ROOT, get
from audit_full05_score import infer

from model.probability.segment_prior import SegmentPrior


def verify(ds, limit):
    weights = str(Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B")
    model = SegmentPrior(weights)
    _, history = get(ds)
    cases = {}
    for path in sorted((ROOT / "acoustic").glob(ds + ".*.jsonl")):
        with path.open() as f:
            for r in islice(map(json.loads, f), limit):
                cases[r["id"]] = r
        if len(cases) >= limit:
            break
    assert len(cases) == limit
    q = {r["id"]: r for r in map(json.loads, (ROOT / "final" / (ds + ".jsonl")).open())}
    n = 0
    start = time.monotonic()
    target = {}
    for u, r in cases.items():
        z = infer(model, history[u][1], q[u], r)
        target[u] = z
        n += 1
        if n % 10 == 0:
            print(ds, n, round(time.monotonic() - start, 1))
    # Keep every utterance in history without evaluating incomplete alignments as production data.
    # The diagnostic subset uses the very same scorer and a frozen past.
    from exp.reflect_bayes05 import score
    from model.probability.bayes05 import context

    for u, r in cases.items():
        prompt = context(history[u][1], q[u]["public_prior"])
        got = score(model, r["fifth"] or r["placebo"], prompt)
        ref = target[u]["outputs"]["160"]
        assert [s["losses"] for s in got["segments"]] == ref["losses"]
        assert got["texts"] == [ref["text"]] and got["context_sha256"] == ref["sha"]
    print(ds, limit, "all losses match", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    verify(sys.argv[1], int(sys.argv[2]))
