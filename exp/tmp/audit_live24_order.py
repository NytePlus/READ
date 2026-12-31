# 实验目的：在锁定的候选上使用同一个正式入口，把检索片段放在真实历史之后，再比较逐段分数。
# Snapshots | filtering policies | global weight | labels in model context
#       2+1 |                  2 |      2 or 2.5 | 0
"""Run exp.reflect_public with the same history and the same candidate paths on each snapshot."""

from pathlib import Path
import argparse
import json
import os
from types import SimpleNamespace

from audit_live24 import LIVE, prepare
from audit_live24_entry import load, save
from audit_live24_enrich import Sources
from audit_live24_replay import compare
from audit_short24 import ROOT, SIZES
from eval.postedit import stage_name
from exp.reflect_public import run
from model.probability.segment_prior import SegmentPrior


class Cached:
    """Reuse a score only when the full shared prompt and entire segment input match."""

    def __init__(self, model):
        self.model = model
        self.memo = {}

    def losses(self, prompt, segments, normalize, *, draft_texts=None):
        key = (prompt, json.dumps([segments, draft_texts], sort_keys=True))
        if key not in self.memo:
            self.memo[key] = self.model.losses(prompt, segments, normalize, draft_texts=draft_texts)
        return self.memo[key]


def benchmark(model, tag, label, folder, source, filtered, *, weight, snapshot=None, base_dir=None):
    snap = snapshot
    if snap is None:
        snap = Sources("single", source, distinct=bool(filtered))
        if filtered:
            snap.root = LIVE / filtered
    root = LIVE / tag / label
    root.mkdir(parents=True, exist_ok=True)
    inferences = [(item, compare(item, snap)[-1]) for item in prepare()]
    result = []
    for ds in SIZES:
        d = root / ds
        d.mkdir(exist_ok=True)
        items = [(item[2], row) for item, row in inferences if item[1] == ds]
        args = SimpleNamespace(
            input=d / "hyp.jsonl",
            dataset=ds,
            prior_transcripts=ROOT / "prior" / (ds + ".jsonl"),
            run_dir=root,
            llm_dir=root,
            out=d / "final.jsonl",
            lm_weight=weight,
            evidence_last=True,
        )
        if base_dir is not None:
            args.base_run_dir = base_dir
            args.gamma = 0.05
            args.read_tau = 0.10
        save(args.input, [dict(id=q["id"], hyp=q["current"]) for q, row in items])
        save(root / (ds + ".jsonl"), [row for q, row in items])
        stage = stage_name("segments", root, ds)
        records = load(LIVE / folder / "score" / (ds + ".jsonl"))
        aligned = []
        for q, row in items:
            base = records[q["id"]]
            assert row["texts"] == [base["edited"]]
            seq = base["fifth"] or base["placebo"]
            aligned.append(dict(id=q["id"], segments=[dict(texts=x["texts"], reads=x["reads"]) for x in seq]))
        save(d / (stage + ".0-of-1.jsonl"), aligned)
        run(args, model)
        for uid, r in load(args.out).items():
            if base_dir is not None:
                assert r["gamma"] == 0.05 and r["read_tau"] == 0.10
            result.append(dict(id=uid, scores={"tail": [seg["losses"] for seg in r["segments"]]}))
        print(label, ds, len(result), "prefills", len(model.memo), flush=True)
    assert len(result) == 24
    save(LIVE / (tag + "-" + label + ".jsonl"), result)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("model", type=Path)
    p.add_argument("--weight", type=float, default=2.0)
    p.add_argument("--third", help="New frozen validation pair scored in this job")
    p.add_argument(
        "--enhanced", action="store_true", help="Repeat three retrieval snapshots with the edition fallback"
    )
    args = p.parse_args()
    prior = Cached(SegmentPrior(str(args.model)))
    if args.enhanced:
        from audit_live24_editions import EditionSources

        for i, label in enumerate(("first", "second", "third"), 1):
            source = LIVE if i == 1 else LIVE / ("live" + str(i))
            for distinct in (False, True):
                key = ("enhancedStrict" if distinct else "enhanced") + str(i)
                name = ("distinct" + str(i)) if distinct else label
                snap = EditionSources(source, LIVE / "live3", LIVE / key, distinct=distinct)
                benchmark(
                    prior,
                    args.tag,
                    name,
                    args.tag + "/" + key + "/number",
                    source,
                    None,
                    weight=args.weight,
                    snapshot=snap,
                )
        raise SystemExit(0)
    bundles = [
        ("first", "rdlive24n/number", LIVE, None),
        ("second", "rdlive24r/live2/number", LIVE / "live2", None),
        ("distinct1", "rdlive24t/filtered1/number", LIVE, "filtered1"),
        ("distinct2", "rdlive24t/filtered2/number", LIVE / "live2", "filtered2"),
    ]
    if args.third:
        bundles.extend(
            [
                ("third", args.third + "/live3/number", LIVE / "live3", None),
                ("distinct3", args.third + "/filtered3/number", LIVE / "live3", "filtered3"),
            ]
        )
    for item in bundles:
        benchmark(prior, args.tag, *item, weight=args.weight)
