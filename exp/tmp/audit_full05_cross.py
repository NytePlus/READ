# 实验目的：在两次实验都覆盖的语音上，分别切换第五路、历史、检索和预算，只用已冻结的输入复算 0.5B。
# Rows | conditions | matched originals | same fifth and identical alignment
#   22 |         16 |             44/44 |                              11/22
"""No evaluation text, target vocabulary, forced choices, new Flash calls or live searches."""

import json
import os
from itertools import product
from pathlib import Path

from audit_full05_draft import ROOT, get, line
from eval.postedit import stage_name
from exp.chapter_sources import citations
from exp.postedit import hypotheses
from exp.postedit_context import contexts
from exp.reflect_bayes05 import score
from exp.reflect_table2 import rows_at
from model.probability.bayes05 import MAX_UNITS, WEIGHT, context, validate_checkpoint

DEVELOPMENT = ROOT.parent / "live24/rb05final/distinct4"
PRODUCTION = ROOT / "production"
DEST = ROOT / "cross"
LIMITS = {"160": MAX_UNITS, "all": None}


def rows(path, ids):
    data = {}
    with path.open() as source:
        for item in map(json.loads, source):
            u = item["id"]
            if u in ids:
                assert u not in data
                data[u] = item
    assert data.keys() == ids.keys()
    return data


def streams(folder, ds, llm):
    return rows_at(folder, ds, stage_name("segments", llm, ds))


def source_data(ds):
    ids = hypotheses(DEVELOPMENT / ds / "hyp.jsonl")
    text, recent = get(ds)
    prior = ROOT.parent / "verify24/prior" / (ds + ".jsonl")
    known = contexts(ds, ids, prior, "prev20")
    dev = rows(DEVELOPMENT / (ds + ".jsonl"), ids)
    real = rows(ROOT / "final" / (ds + ".jsonl"), ids)
    cache = ROOT.parent / "live24/chapter05/publications.jsonl"
    titles = citations(ds, ids, dev, cache)
    a = streams(DEVELOPMENT, ds, DEVELOPMENT)
    b = streams(PRODUCTION, ds, ROOT / "final")
    assert ids.keys() == a.keys() and b.keys() == text.keys()
    for u in ids:
        assert text[u] == ids[u]
        seq = {"d": a[u]["segments"], "f": b[u]["segments"]}

        def path(source, index):
            return " ".join(s["texts"][index] for s in seq[source] if s["texts"][index])

        assert all(path("d", j) == path("f", j) for j in range(4))
        if path("d", 4) == path("f", 4):
            assert seq["d"] == seq["f"]
        history = {"d": known[u][1], "f": recent[u][1]}
        evidence = {"d": titles.get(u) or dev[u]["public_prior"], "f": real[u]["public_prior"]}
        yield u, seq, history, evidence


def run(ds, prior):
    DEST.mkdir(exist_ok=True)
    ids = hypotheses(DEVELOPMENT / ds / "hyp.jsonl")
    dev = rows(DEVELOPMENT / ds / "result.jsonl", ids)
    test = rows(PRODUCTION / ds / "decisions.jsonl", ids)
    dest = DEST / (ds + ".jsonl")
    seen = set()
    with dest.with_suffix(".pending").open("w") as out:
        for u, seq, history, evidence in source_data(ds):
            assert u not in seen
            seen.add(u)
            outputs, calls = {}, {}
            for fifth, h, p in product("fd", repeat=3):
                for label, size in LIMITS.items():
                    prompt = context(history[h], evidence[p], size)
                    key = (fifth, prompt)
                    if key not in calls:
                        calls[key] = score(prior, seq[fifth], prompt)
                    result = calls[key]
                    outputs[fifth + h + p + "-" + label] = result
            assert dict(id=u, **outputs["ddd-160"]) == dev[u]
            assert dict(id=u, **outputs["fff-160"]) == test[u]
            out.write(line(dict(id=u, outputs=outputs)))
    assert seen == ids.keys() and len(seen) == {"LS-clean": 12, "LS-other": 10}[ds]
    dest.with_suffix(".pending").replace(dest)
    print("cross", ds, len(ids), 16, "two original outputs reproduced per utterance")


if __name__ == "__main__":
    from model.probability.segment_prior import SegmentPrior

    assert MAX_UNITS == 160 and WEIGHT == 2.5
    prior = SegmentPrior(str(Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B"))
    validate_checkpoint(prior.model.config)
    for name in ("LS-clean", "LS-other"):
        run(name, prior)
