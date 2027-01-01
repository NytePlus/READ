# 实验目的：用删项和逐组交换对照复查冻结的检索响应如何改变给语言模型的引文。
# Archived plan + current DDGS | Omissions | Unchanged citation | Changed citation
# Utterance 12, source_archive |         5 |                  4 |                1
# Utterance 12, role swaps    | 32 trials | 8 match current    | 8 match old Dev
"""Offline sensitivity check up to citation selection. No API, ASR scoring or cache writes."""

import argparse
import json
import os
from copy import deepcopy

from audit_devfull_evidence import collect, digest, replies, task
from audit_devfull_repeat import DX, cases, check_origin
from model.backends.chapter_sources import citation
from model.backends.live_search import archive_host
from model.backends.public_sources import grounded_cues
from model.backends.spelling import link_sources


def without_one(response, role):
    """Yield one-based positions. Each trial keeps the other sources and their order."""
    for i in range(len(response["results"][role]["hits"])):
        copy = deepcopy(response)
        copy["results"][role]["hits"].pop(i)
        yield i + 1, copy


def replay(q, plan, primary, extra):
    _, docs, stats, _ = collect(q["ds"], q, plan, primary, extra)
    hyp, draft = q["hyp"], plan["draft"]["generated"]
    allowed = grounded_cues(hyp, draft, plan["spell"], docs)
    links = {k: d for k, d in link_sources(hyp, draft, docs).items() if k in allowed}
    fallback = stats["fallback_title"]
    prior = citation(docs, links, fallback)
    archive = [d for d in docs if archive_host(d["site"])]
    return (
        docs,
        prior,
        dict(
            edition_used=stats["edition_used"],
            links=len(links),
            library_titles=[d["title"] for d in archive],
            title_fallback=fallback if not links and not archive else "",
        ),
    )


def compare_responses(number, q, plan, primary, extra):
    """Swap whole hit lists for identical requests. Leave cached book fragments untouched."""
    from itertools import combinations

    from audit_fifth_base import read, rows
    from audit_live24_editions import EditionSources, LIVE
    from model.probability.bayes05 import context

    if DX.parent.name != "oldplan" or not plan["reused"]:
        raise ValueError("Use the archived DDGS plan replay")
    uid, ds = q["id"], q["ds"]
    previous = read(LIVE / "rb05final" / "distinct4" / ds / "contexts.json")[uid]
    current = rows(DX / "run" / "final" / ds / "contexts.jsonl")[uid]
    if current.get("supplement") or previous.get("supplement"):
        raise ValueError("Only compare citations without a chapter override")
    cache = EditionSources(LIVE / "fresh4", LIVE / "fresh4", LIVE / "enhancedStrict4", distinct=True)
    first = task(ds, q, plan)
    retry = collect(ds, q, plan, primary)[0]
    key = digest(first)
    follow = digest(retry) if retry else None
    changed = {}
    for job, records in ((first, primary), (retry, extra)):
        if not job:
            continue
        for name, query in job["calls"]:
            data = (
                cache.editions
                if name in {"edition", "term"}
                else cache.extra
                if name.startswith("source_")
                else cache.base
            )
            before = data[number, name.removeprefix("source_")]
            if before["query"] != query:
                raise ValueError("Mismatched query")
            if before["hits"] != records[digest(job)]["results"][name]["hits"]:
                changed[name] = before["hits"]

    variants = []
    for count in range(len(changed) + 1):
        for restored in combinations(changed, count):
            base = {key: deepcopy(primary[key])}
            additional = {follow: deepcopy(extra[follow])} if retry else {}
            for name in restored:
                target = base[key] if name in base[key]["results"] else additional[follow]
                hits = changed[name]
                target["results"][name].update(hits=hits, status="ok" if hits else "empty")
            _, quote, details = replay(q, plan, base, additional)
            prompt = context(q["history"], quote)
            if not restored and prompt != current["text"]:
                raise ValueError("The original run must match the archived input")
            variants.append(
                dict(
                    restored=restored,
                    same_current=prompt == current["text"],
                    same_dev=prompt == previous["text"],
                    **details,
                )
            )
    for row in variants:
        print(json.dumps(row, ensure_ascii=False))


def audit(number, role, compare_dev):
    from audit_fifth_base import rows

    q, plan = list(cases())[number - 1]
    row = rows(DX / "resolved" / "candidates.jsonl")[q["id"]]
    check_origin(q, row)
    primary, extra = replies("repeat25-base"), replies("repeat25-ed")
    key = digest(task(q["ds"], q, plan))
    original = primary[key]
    result = original["results"]
    if not compare_dev and not result.get(role, {}).get("hits"):
        raise ValueError("No hits for requested role")
    docs, prior, details = replay(q, plan, primary, extra)
    if docs != row["docs"] or prior != row["candidate"]["public_prior"]:
        raise ValueError("The baseline does not reproduce the frozen citation")
    if compare_dev:
        return compare_responses(number, q, plan, primary, extra)
    print(json.dumps(dict(number=number, role=role, removed=0, **details), ensure_ascii=False))
    for i, trial in without_one(original, role):
        # Missing follow-up requests must fail closed. Never ask a service for new data.
        _, other, details = replay(q, plan, {key: trial}, extra)
        print(
            json.dumps(
                dict(
                    removed=i,
                    title=result[role]["hits"][i - 1]["title"],
                    same_citation=other == prior,
                    **details,
                ),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    if not __debug__ or "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ:
        raise RuntimeError("Run offline, with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("number", type=int, choices=range(1, 25))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-dev", action="store_true")
    mode.add_argument("--role", choices=("archive", "source_archive"), default="source_archive")
    args = parser.parse_args()
    audit(args.number, args.role, args.compare_dev)
