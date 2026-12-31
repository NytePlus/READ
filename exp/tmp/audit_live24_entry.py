# 实验目的：将同一组实时校稿和已对齐五路回放到正式入口，核对每个分段的 NLL 和赢家。
# Inputs | corpus projections | size of candidate set
#     24 |                  3 | 5
"""Frozen I/O for the offline guard6 command. No labels are opened here."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from audit_live24 import LIVE, prepare, read
from audit_live24_enrich import Sources
from audit_live24_replay import compare
from audit_short24 import ROOT, SIZES
from eval.postedit import stage_name
from exp.reflect_public import context, decode, run
from model.backends.grounded_postedit import passages


def load(p):
    lines = list(map(json.loads, p.read_text().splitlines()))
    d = {r["id"]: r for r in lines}
    assert len(lines) == len(d)
    return d


def save(p, rows):
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if p.exists():
        assert p.read_text() == text
    else:
        with p.open("x") as f:
            f.write(text)


def check(key, tag, prior_id, weight, model):
    snap = Sources("single")
    inferences = [(item, compare(item, snap)[-1]) for item in prepare()]
    if key.endswith("/single"):
        # Pre-inflection control uses the previously frozen stream, including its own text.
        for item, row in inferences:
            original = read(LIVE / "single/requests" / row["id"] / "output.json")
            row["texts"] = [original["text"]]
            row["reason"] = original["reason"]
            row.pop("number_accepted", None)
            row.pop("number_checked", None)
    root = LIVE / tag
    root.mkdir(exist_ok=True)
    cached = load(LIVE / (prior_id + ".jsonl"))
    total = 0
    maxgap = 0.0
    for ds in SIZES:
        subset = [(item[2], row) for item, row in inferences if item[1] == ds]
        source = root / ds
        source.mkdir(exist_ok=True)
        save(root / (ds + ".jsonl"), [row for q, row in subset])
        save(source / "hyp.jsonl", [dict(id=q["id"], hyp=q["current"]) for q, row in subset])
        args = SimpleNamespace(
            input=source / "hyp.jsonl",
            llm_dir=root,
            dataset=ds,
            prior_transcripts=ROOT / "prior" / (ds + ".jsonl"),
            run_dir=root,
            out=source / ("gpu.jsonl" if model else "recorded.jsonl"),
            lm_weight=weight,
        )
        score = load(LIVE / key / "score" / (ds + ".jsonl"))
        stage = stage_name("segments", root, ds)
        inputs = []
        expected = []
        for q, row in subset:
            uid = q["id"]
            rec = score[uid]
            assert row["texts"] == [rec["edited"]]
            parts = rec["fifth"] or rec["placebo"]
            inputs.append(dict(id=uid, segments=[dict(texts=x["texts"], reads=x["reads"]) for x in parts]))
            doc = read(LIVE / "single/requests" / uid / "proof.json")
            prev = passages(doc["evidence"], doc["links"])
            expected.append((context(prev, q["history"]), cached[uid]["scores"]["related"]))
        save(source / (stage + ".0-of-1.jsonl"), inputs)

        class Frozen:
            def losses(self, prompt, segments, normalize):
                prior, values = expected.pop(0)
                assert prompt == prior
                return values

        run(args, model or Frozen())
        rows = load(args.out)
        for item in inputs:
            uid = item["id"]
            target = cached[uid]["scores"]["related"]
            result = rows[uid]
            assert result["texts"] == [decode(item["segments"], target, weight)[0]]
            for y, seg in zip(target, result["segments"], strict=True):
                maxgap = max(maxgap, max(abs(a - b) for a, b in zip(y, seg["losses"], strict=True)))
                total += 1
    print("production CLI matched", len(inferences), "segments", total, "max_delta", maxgap)
    assert maxgap < 1e-5


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("key")
    p.add_argument("tag")
    p.add_argument("priors")
    p.add_argument("--weight", type=float, default=5.0)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    model = None
    if args.model:
        from model.probability.segment_prior import SegmentPrior

        model = SegmentPrior(str(args.model))
    check(args.key, args.tag, args.priors, args.weight, model)
