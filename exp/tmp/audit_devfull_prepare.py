# 实验目的：按句构造最多 20 句的真实前文，只保留早于当前句的同章转写。
# Dataset     | Utterances | Prior GT | No prior | Future entries
# LS-clean    |       2620 |     2533 |       87 |              0
# ASRU-test   |      16152 |        0 |    16152 |              0
"""Offline projection. Only this stage opens the transcripts, without any API credentials."""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from audit_devfull_plan import ROOT, SIZES, line
from exp.postedit import hypotheses
from exp.postedit_context import position, validate_line

DST = Path(os.environ["DEVFULL"])


def group(ds, uid):
    if ds == "ASRU-test":
        return uid, 0
    return position(ds, uid)


def causal(ds, inputs, labels):
    """Emit the current input BEFORE adding its transcript to the preceding window."""
    buckets = defaultdict(dict)
    for uid in inputs:
        key, i = group(ds, uid)
        if i in buckets[key]:
            raise ValueError("Duplicate segment index")
        buckets[key][i] = uid
    for key, members in sorted(buckets.items()):
        past = []
        for ix, uid in sorted(members.items()):
            assert len(past) <= 20 and all(group(ds, p)[0] == key and group(ds, p)[1] < ix for p in past)
            yield dict(id=uid, hyp=inputs[uid], preceding=past, history="\n".join(labels[p] for p in past))
            if ds != "ASRU-test" and labels[uid].strip():
                validate_line(labels[uid])
                past = (past + [uid])[-20:]


def prepare(ds):
    src = ROOT / "input" / (ds + ".jsonl")
    inputs = hypotheses(src)
    if len(inputs) != SIZES[ds]:
        raise ValueError("Input size changed")
    labels = {}
    if ds != "ASRU-test":
        manifest = Path(os.environ["R"]) / "data" / (ds + ".jsonl")
        with manifest.open() as f:
            for row in map(json.loads, f):
                if row["id"] in labels:
                    raise ValueError("Duplicate label")
                labels[row["id"]] = row["text"]
        if labels.keys() != inputs.keys():
            raise ValueError("Unexpected history source")
    dest = DST / "source" / (ds + ".jsonl")
    records = list(causal(ds, inputs, labels))
    payload = "".join(line(v) for v in records)
    if not dest.exists():
        with dest.open("x") as f:
            f.write(payload)
    if dest.read_text() != payload:
        raise ValueError("Stale history")
    print(
        ds,
        len(records),
        "with_prior",
        sum(bool(v["history"]) for v in records),
        "max",
        max(len(v["preceding"]) for v in records),
        "empty",
        sum(not h.strip() for h in inputs.values()),
    )


if __name__ == "__main__":
    if "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ or not __debug__:
        sys.exit("Run offline with assertions enabled")
    os.umask(0o077)
    for directory in (
        "source",
        "cache",
        "log",
        "chapter",
        "prompts",
        "run",
        "acoustic",
        "report",
        "resolved",
        "input",
        "final",
    ):
        (DST / directory).mkdir(exist_ok=True, parents=True)
    for dataset in SIZES:
        prepare(dataset)
