# 实验目的：按 Dev 严格第 4 轮逐句投影公开检索请求，分离联网端、网关和评分端。
# Stage     | Unique main queries | Restrictions
# LS-clean  |               11744 | Public books and terms
# ASRU-test |                4816 | Planner-proposed public terms only
"""Split the public editor at the network boundary. Do not inspect any current labels."""

import argparse
import gzip
import hashlib
import json
import os
import re
from collections import Counter

from audit_devfull_plan import DX, SIZES, editor, line, plans, source
from audit_full05_search import NO_PRIVATE, PUBLIC_TYPE

from model.backends.live_search import SEARCH_ID as DDGS_ID
from model.backends.searxng_search import SEARCH_ID as SEARXNG_ID
from model.backends.public_sources import prefixes, source_query
from model.backends.spelling import _BLOCK
from model.backends.term_corpus import separate
from model.backends.term_postedit import PRIVATE
from model.backends.web_search import public_query_text


ENGINE = os.environ.get("DEVFULL_SEARCH", "ddgs")
if ENGINE not in {"ddgs", "searxng"}:
    raise ValueError("Unknown public retrieval backend")
SEARCH_ID = DDGS_ID if ENGINE == "ddgs" else SEARXNG_ID
WEB = DX / "web" / ENGINE
PROVIDER = "devfull-" + SEARCH_ID + "-strict4"


def digest(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def identifier(ds, lo, hi, stage):
    return f"{ds}-{lo:05d}-{hi:05d}-{stage}"


def save(name, jobs):
    WEB.mkdir(exist_ok=True, parents=True)
    path = WEB / (name + ".req")
    data = "".join(line(v) for v in jobs.values())
    if path.exists():
        if path.read_text() != data:
            raise ValueError("Changed search projection")
    else:
        with path.open("x") as f:
            f.write(data)
    print(name, "groups", len(jobs), "queries", sum(len(v.get("calls", [])) for v in jobs.values()))


def replies(name):
    bundle = WEB / (name + ".req")
    with bundle.open() as f:
        jobs = {digest(x): x for x in map(json.loads, f)}
    path = WEB / (name + ".ans.gz")
    result = {}
    if jobs:
        with gzip.open(path, "rt") as f:
            for row in map(json.loads, f):
                k = row["key"]
                if k not in jobs or k in result or row["provider"] != SEARCH_ID:
                    raise ValueError("Unknown reply")
                if "calls" in jobs[k]:
                    if set(row["results"]) != {a for a, _ in jobs[k]["calls"]}:
                        raise ValueError("Incomplete retrieval trace")
                result[k] = row
    if result.keys() != jobs.keys():
        raise ValueError("Missing search responses")
    return result


def allowed(ds, hyp, draft, query, scope, row):
    """Apply the authorized public-term scope before the network handoff."""
    uq = query.replace('"', "")
    try:
        public_query_text(uq, hyp)
    except ValueError:
        return False
    if _BLOCK.search(uq) or re.search(r"\b(?:password|secret|token|api[-_ ]?key)\b|\d{5}", uq, re.I):
        return False
    if ds.startswith("LS-") or ds == "SPGI-val":
        return True
    # The mixed corpora are not published books. Only send public knowledge terms.
    if NO_PRIVATE.search(uq) or PRIVATE.search(uq) or not PUBLIC_TYPE.search(uq):
        return False
    if len(uq) > 40 or len(uq.split()) > 5 or len(re.findall(r"[\u3400-\u9fff]", uq)) > 12:
        return False
    if not separate(uq, [hyp, draft]):
        return False
    return any(
        decision.get("kind") == "term" and decision["query"] == uq
        for decision in (row[k].get("lookup", {}) for k in ("spell", "source"))
    )


def base_calls(q, row):
    e = editor(q)
    hyp, draft, plan, src = q["hyp"], row["draft"]["generated"], row["spell"], row["source"]
    calls = e.queries(hyp, draft, plan)
    try:
        second = source_query(hyp, draft, plan, src)
    except ValueError:
        second = ""
    if second:
        calls.extend([(second, "source_archive"), (second, "source_general")])
    return [[role, value] for value, role in calls if value]


def select(ds, q, row, calls):
    hyp, draft = q["hyp"], row["draft"]["generated"]
    safe = [[s, t] for s, t in calls if allowed(ds, hyp, draft, t, s, row)]
    if not safe:
        return {}
    return dict(calls=safe, stems=prefixes(row["spell"], row["source"]))


def task(ds, q, row):
    if "skip" in row:
        return {}
    return select(ds, q, row, base_calls(q, row))


def collect(ds, q, row, primary, supplemental=None):
    """Run the unmodified Dev ranking/filtering, recording its exact requested retry."""
    a = task(ds, q, row)
    one = primary[digest(a)] if a else {}
    by_role = dict(a.get("calls", []))
    needed = []
    books = dict(one.get("books", {}))
    extra = {}
    if supplemental is not None:
        b = collect(ds, q, row, primary)[0]
        if b:
            extra = supplemental[digest(b)]
            by_role.update(b["calls"])
            for url, item in extra["books"].items():
                books.setdefault(url, item)
    counts = Counter()

    def lookup(query, role):
        counts["logical"] += 1
        if role in {"term", "edition"}:
            needed.append([role, query])
            stream = extra
        else:
            stream = one
        if role not in by_role:
            counts["restricted"] += 1
            return []
        if by_role[role] != query:
            raise ValueError("Search request mismatch")
        result = stream["results"][role]
        counts["sent"] += 1
        counts[result["status"]] += 1
        if result["hits"]:
            counts["pages"] += len(result["hits"])
        return result["hits"]

    def read_fragments(url, stems):
        if stems != prefixes(row["spell"], row["source"]):
            raise ValueError("Unexpected spelling cue")
        return books[url]["fragments"]

    e = editor(q, provider_id=PROVIDER, lookup=lookup, read_fragments=read_fragments)
    docs, stats = e.collect(q["hyp"], row["draft"]["generated"], row["spell"], row["source"])
    if stats["failed_searches"] or counts["logical"] != stats["searches"]:
        raise ValueError("Invalid search replay")
    stats["failed_searches"] = counts["error"]
    return select(ds, q, row, needed), docs, stats, counts


def export(ds, lo, hi, stage):
    data = source(ds)
    cache = plans(ds, data)
    if not (0 <= lo < hi <= len(cache)):
        raise ValueError("Batch not finished")
    primary = replies(identifier(ds, lo, hi, "base")) if stage == "ed" else None
    jobs = {}
    counts = Counter()
    for uid in list(data)[lo:hi]:
        q, row = data[uid], cache[uid]
        if "skip" in row:
            counts["skip"] += 1
            continue
        if stage == "base":
            calls = base_calls(q, row)
            args = select(ds, q, row, calls)
            counts["planned"] += len(calls)
        else:
            args, _, stats, _ = collect(ds, q, row, primary)
            counts["planned"] += stats["edition_queries"]
        if args:
            jobs[digest(args)] = args
            counts["permitted"] += len(args["calls"])
    save(identifier(ds, lo, hi, stage), jobs)
    print(ds, lo, hi, stage, dict(counts))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=SIZES)
    p.add_argument("lo", type=int)
    p.add_argument("hi", type=int)
    p.add_argument("stage", choices=("base", "ed"))
    args = p.parse_args()
    export(**vars(args))
