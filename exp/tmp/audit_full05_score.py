# 实验目的：在相同分段上比较共享检索上下文的硬截断长度，所有系统均按同一公式独立选段。
# Primary | READ scale | Qwen2-0.5B NLL scale | case | explicit history
# 160 units | 1.0 | 2.5 | title | earlier frozen hypotheses, 20
"""No reference or target access. Inputs are locked before any metric evaluation."""

import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from audit_full05_draft import ROOT, SIZES, get, line

from model.backends.term_postedit import input_hash
from model.probability.bayes05 import (
    MAX_UNITS,
    UNIT,
    WEIGHT,
    context,
    decode,
    normalize,
    validate_checkpoint,
)
from model.probability.segment_prior import SegmentPrior


def variants(history, q):
    full, web, local = q["public_prior"], q["web_prior"], q["local_prior"]
    if full != "\n".join(filter(None, (local, web))):
        raise ValueError("Combined evidence changed")
    return {
        "full": context(history, full, None),
        **{str(k): context(history, full, k) for k in (64, 96, 128, 160, 256)},
        "none": context("", "", None),
        "history": context(history, "", None),
        "retrieval": context("", full, None),
        "history_last": context(full, history, MAX_UNITS),
        "no_web": context(history, local, MAX_UNITS),
        "no_local": context(history, web, MAX_UNITS),
    }


def infer(prior, history, q, row):
    seq = row["fifth"] or row["placebo"]
    inputs = variants(history, q)
    saved = {}
    values = {}
    main = str(MAX_UNITS)
    for name, prompt in inputs.items():
        if prompt not in saved:
            nll = prior.losses(prompt, seq, normalize)
            text, trace = decode(seq, nll)
            count = min(4096, len(prior.tokenizer.encode(prompt, add_special_tokens=False)))
            saved[prompt] = dict(
                text=text,
                tokens=count,
                units=len(UNIT.findall(prompt)),
                sha=hashlib.sha256(prompt.encode()).hexdigest(),
                indices=[s["index"] for s in trace],
                losses=nll,
            )
        values[name] = saved[prompt]
    for prompt in saved:
        assert len(saved[prompt]["indices"]) == len(seq)
    # Same prompt as the five-way run, independently aligned four ASR paths.
    four = row["four"]
    losses = prior.losses(inputs[main], four, normalize)
    path = [
        min(range(4), key=lambda i: (s["reads"][i] + WEIGHT * cost[i], s["reads"][i], s["texts"][i]))
        for s, cost in zip(four, losses, strict=True)
    ]
    text = " ".join(s["texts"][j] for s, j in zip(four, path, strict=True) if s["texts"][j])
    return dict(id=row["id"], row_hash=row["row_hash"], weight=WEIGHT, four=text, outputs=values)


def run(ds, rank, parts):
    assert ds in SIZES and 0 <= rank < parts and MAX_UNITS == 160 and WEIGHT == 2.5
    prior = SegmentPrior(str(Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B"))
    validate_checkpoint(prior.model.config)
    data, hist = get(ds)
    path = ROOT / "final" / (ds + ".jsonl")
    choices = {u["id"]: u for u in map(json.loads, path.open())}
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(choices) == SIZES[ds] and choices.keys() == data.keys()
    eligible = {u for i, u in enumerate(data) if i % parts == rank}
    if not 0 <= rank < parts:
        raise ValueError("Invalid rank")
    files = [ROOT / "acoustic" / f"{ds}.{rank}-of-{parts}.jsonl"]
    if not files[0].is_file():
        raise FileNotFoundError(files[0])
    dst = ROOT / "run" / f"{ds}.{rank}-of-{parts}.jsonl"
    start = time.monotonic()
    with dst.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.seek(0)
        seen = set()
        for r in map(json.loads, f):
            u = r["id"]
            if u in seen or r["row_hash"] != sha or u not in eligible:
                raise ValueError("Stale partial")
            seen.add(u)
        encountered = set()
        print("resume", ds, rank, len(seen), "of", len(eligible))
        for src in files:
            for r in map(json.loads, src.open()):
                u = r["id"]
                if u not in eligible:
                    raise ValueError("Unexpected alignment ID")
                assert u not in encountered and r["row_hash"] == sha
                encountered.add(u)
                if u in seen:
                    continue
                q = choices[u]
                history = hist[u][1]
                assert q["request_sha256"] == input_hash(ds, data[u], history)
                assert q["texts"] == [r["edited"]]
                result = infer(prior, history, q, r)
                f.write(line(result))
                seen.add(u)
                if len(seen) in (1, 10, 25, 50) or len(seen) % 100 == 0:
                    f.flush()
                    print(ds, rank, len(seen), len(eligible), round(time.monotonic() - start, 1))
    assert eligible == seen == encountered
    print("done", ds, rank, len(seen), sha)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
