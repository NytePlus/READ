# 实验目的：严格检查完整批次和指纹，按同章历史书目补充检索，再生成各路共享的 LM 输入。
# Corpus    | Utterances | Past GT | Public context | Same-chapter excerpts
# LS-clean  |       2620 |    2533 |           2449 |                    22
# ASRU-test |      16152 |       0 |            667 |                     0
"""Offline. Never open evaluation labels, a target list or any API credentials."""

import argparse
import os
import re
from collections import Counter

from audit_devfull_evidence import PROVIDER, digest, replies, save
from audit_devfull_finish import batch_sha, resolved, lang
from audit_devfull_plan import DX, SIZES, ROOT, editor, source, plans, rows, line
from audit_devfull_prepare import group
from eval.postedit import load_candidates
from exp.chapter_sources import project, citations
from exp.postedit import hypotheses
from model.probability.bayes05 import context, UNIT, MAX_UNITS


def materialize(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(map(line, records))
    if not path.exists():
        with path.open("x") as fp:
            fp.write(payload)
    if path.read_text() != payload:
        raise ValueError("Inconsistent cached artifact")


def batches(ds):
    begin = 0
    for path in sorted((DX / "resolved").glob(ds + "-*-fifth.jsonl")):
        match = re.fullmatch(re.escape(ds) + r"-(\d{5})-(\d{5})-fifth.jsonl", path.name)
        if match is None:
            raise ValueError("Unknown batch")
        lo, hi = map(int, match.groups())
        if begin != lo or not (lo < hi <= SIZES[ds]) or path != resolved(ds, lo, hi):
            raise ValueError("Missing or overlapping rows")
        yield lo, hi, path
        begin = hi
    if begin != SIZES[ds]:
        raise ValueError("Incomplete dataset")


def seal(ds):
    source_rows = source(ds)
    inputs = hypotheses(ROOT / "input" / (ds + ".jsonl"))
    data = plans(ds, source_rows)
    assert len(data) == len(inputs) == SIZES[ds] and data.keys() == inputs.keys()
    choices = {}
    stats = Counter()
    for lo, hi, path in batches(ds):
        want = batch_sha(ds, lo, hi, source_rows, data)
        for uid, r in zip(list(source_rows)[lo:hi], rows(path), strict=True):
            q, c = source_rows[uid], r["candidate"]
            e = editor(q, provider_id=PROVIDER)
            if not (
                uid == r["id"] == c["id"]
                and c["dataset"] == ds
                and c["language"] == lang(ds)
                and r["batch_sha"] == want
                and c["request_sha256"] == e.fingerprint(inputs[uid])
                and c["web"] == "public"
                and c["distinct_excerpts"]
                and c["edition_retry"]
                and len(c["texts"]) == 1
                and isinstance(c["texts"][0], str)
            ):
                raise ValueError("Unverified fifth stream")
            choices[uid] = c
            stats.update(r["web"])
            stats.update(edits=c["reason"] == "edit", with_web_prior=bool(c.get("public_prior")))
    assert choices.keys() == inputs.keys()
    materialize(DX / "final" / (ds + ".jsonl"), (choices[u] for u in inputs))
    materialize(DX / "input" / (ds + ".jsonl"), (dict(id=u, hyp=h) for u, h in inputs.items()))
    print("sealed", ds, len(inputs), dict(stats))


def chapter(ds, finish):
    data = hypotheses(DX / "input" / (ds + ".jsonl"))
    selected = load_candidates(DX / "final", ds, [data])
    assert len(data) == SIZES[ds]
    manifest = project(ds, selected, order=group)
    jobs = {digest(j): j for entries in manifest.values() for j in entries}
    name = ds + "-chapter"
    save(name, jobs)
    if not finish and jobs:
        return
    cache = DX / "chapter" / (ds + ".jsonl")
    result = replies(name)
    materialize(cache, (dict(**j, fragments=result[k]["fragments"]) for k, j in jobs.items()))
    quotes = citations(ds, data, selected, cache, order=group)
    causal = source(ds)
    records = []
    for uid, text in data.items():
        q = causal[uid]
        assert text == q["hyp"] and uid not in q["preceding"]
        passage = quotes.get(uid) or selected[uid]["public_prior"]
        prompt = context(q["history"], passage)
        assert len(UNIT.findall(prompt)) <= MAX_UNITS
        records.append(dict(id=uid, text=prompt, passage=passage, supplement=bool(quotes.get(uid))))
    materialize(DX / "prompts" / (ds + ".jsonl"), records)
    print(
        "prompts",
        ds,
        len(data),
        "retrieved",
        sum(bool(r["passage"]) for r in records),
        "chapter",
        len(quotes),
    )


if __name__ == "__main__":
    os.umask(0o077)
    if not __debug__ or "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ:
        raise RuntimeError("Offline only")
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=SIZES)
    p.add_argument("--finish", action="store_true")
    args = p.parse_args()
    if not args.finish:
        seal(args.ds)
    chapter(args.ds, args.finish)
