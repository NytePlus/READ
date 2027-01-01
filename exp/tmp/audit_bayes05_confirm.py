# 实验目的：通过正式的书目、五路和贝叶斯入口重新跑八份冻结输入，逐段核对 0.5B 代价。
# Public retrieval snapshots | utterances | segments | lexical positions
#              4 × 2 filters |         24 |       87 | 25 per snapshot
"""Offline replay of live request caches. Datasets contain no reference fields."""

import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from audit_bayes05_score import DS, ROOT
from audit_live24 import LIVE, prepare, read
from audit_live24_editions import EditionSources
from audit_live24_replay import compare

from eval.postedit import stage_name
from exp.chapter_sources import citations, project
from exp.postedit import hypotheses
from exp.postedit_context import contexts
from exp.reflect_bayes05 import parser, run
from model.probability.bayes05 import context
from model.probability.segment_prior import SegmentPrior


def replay(target, label, i, strict, items, prior):
    site = LIVE / (".", "live2", "live3", "fresh4")[i - 1]
    source = LIVE / ("rdlive24w" if i == 4 else "rdlive24v") / label
    snap = EditionSources(
        site,
        site if i == 4 else LIVE / "live3",
        LIVE / (("enhancedStrict" if strict else "enhanced") + str(i)),
        distinct=strict,
    )
    out = target / label
    out.mkdir(parents=True)
    groups = defaultdict(dict)
    for item in items:
        row = compare(item, snap, chapter=True)[-1]
        groups[row["dataset"]][row["id"]] = row
    requests = read(LIVE / "chapter05" / (label + ".json"))
    check = {
        r["id"]: r for r in map(json.loads, (LIVE / "rb05caps" / (label + ".jsonl")).read_text().splitlines())
    }
    trial = "title-hard160kNone"
    complete = 0
    for ds in DS:
        folder = out / ds
        folder.mkdir()
        records = groups[ds]
        frozen = {r["id"]: r for r in map(json.loads, (source / (ds + ".jsonl")).read_text().splitlines())}
        assert (
            all(r["texts"] == frozen[u]["texts"] for u, r in records.items())
            and records.keys() == frozen.keys()
        )
        assert project(ds, records) == {u: v for u, v in requests.items() if u in records}
        (out / (ds + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
        )
        file = folder / "hyp.jsonl"
        shutil.copyfile(source / ds / file.name, file)
        s = stage_name("segments", source, ds)
        new = stage_name("segments", out, ds)
        segs = next((source / ds).glob(s + ".*.jsonl"))
        shutil.copyfile(segs, folder / (new + ".0-of-1.jsonl"))
        cache = LIVE / "chapter05/publications.jsonl"
        args = parser().parse_args(
            [
                "--input",
                str(file),
                "--dataset",
                ds,
                "--run-dir",
                str(out),
                "--llm-dir",
                str(out),
                "--qwen-dir",
                prior.model.config._name_or_path,
                "--prior-transcripts",
                str(ROOT / "prior" / (ds + ".jsonl")),
                "--chapter-cache",
                str(cache),
                "--out",
                str(folder / "result.jsonl"),
            ]
        )
        run(args, prior)
        data = hypotheses(file)
        quotes = citations(ds, data, records, cache)
        history = contexts(ds, data, args.prior_transcripts, "prev20")
        prompts = {}
        for r in map(json.loads, args.out.read_text().splitlines()):
            u = r["id"]
            v = check[u]
            prompt = context(history[u][1], quotes.get(u) or records[u]["public_prior"])
            prompts[u] = dict(text=prompt, supplement=bool(quotes.get(u)))
            assert [s["losses"] for s in r["segments"]] == v["scores"][trial], (label, ds, u)
            complete += len(r["segments"])
        (folder / "contexts.json").write_text(json.dumps(prompts))
    print(label, complete, "segments identical")
    assert complete == 87


if __name__ == "__main__":
    root = LIVE / sys.argv[1]
    prior = SegmentPrior(str(Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B"))
    rows = list(prepare())
    for i, name in enumerate(("first", "second", "third", "fourth"), 1):
        for strict in (False, True):
            replay(root, "distinct" + str(i) if strict else name, i, strict, rows, prior)
