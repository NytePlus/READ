# 实验目的：在集群端完成 Dev 原始证据核验和单次第五路输出，保留所有失败与空输入。
# Corpus    | Utterances | Final edits | Spell plan failed | Source plan failed
# LS-clean  |       2620 |         435 |                 4 |                  3
# ASRU-test |      16152 |        7204 |                 1 |                  3
"""Resolve one immutable batch using only the projected inputs and public replies."""

import argparse
import fcntl
import hashlib
import json
import os
import resource
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_devfull_evidence import PROVIDER, WEB, collect, identifier, replies
from audit_devfull_plan import DX, SIZES, editor, line, plans, request, source
from exp.postedit import candidate
from model.backends.chapter_sources import citation
from model.backends.live_search import archive_host
from model.backends.public_sources import grounded_cues
from model.backends.spelling import RANKED_DOCUMENT_LIMIT, link_sources


def lang(ds):
    return "en" if ds.startswith("LS-") or ds == "SPGI-val" else "zh-en"


def usable(plan):
    """Preserve the absence of an invalid plan and never synthesize a query."""
    if plan.get("failure"):
        return dict(plan, requests=0, input_tokens=0, output_tokens=0, failed_searches=1)
    return plan


def fallback(q, row, docs, stats, reason):
    """A rejected verification keeps the initial draft, with its unchanged retrieved prior."""
    hyp, draft = q["hyp"], row["draft"]["generated"]
    eligible = grounded_cues(hyp, draft, row["spell"], docs)
    links = {k: v for k, v in link_sources(hyp, draft, docs).items() if k in eligible}
    stats = dict(stats)
    stats["chapter"] = dict(stats["chapter"])
    if any(archive_host(d["site"]) for d in links.values()):
        stats["chapter"]["stems"] = []
    public = citation(docs, links, stats.pop("fallback_title"))
    raw = dict(row["draft"])
    for k in ("requests", "input_tokens", "output_tokens"):
        raw[k] += sum(row[p].get(k, 0) for p in ("spell", "source"))
    raw.update(**stats, public_prior=public, verified_count=0, verification_status=reason)
    return raw


def resolve(ds, q, row, primary, additional):
    hyp = q["hyp"]
    e = editor(q, provider_id=PROVIDER)
    raw = row["draft"]
    counts = Counter()
    docs = []
    if "skip" not in row:
        _, docs, stats, counts = collect(ds, q, row, primary, additional)
        raw = request(
            lambda: e.finish_collected(
                hyp, row["draft"], usable(row["spell"]), usable(row["source"]), docs, stats
            )
        )
        if raw.get("failure"):
            counts["verification_rejected"] = 1
            raw = fallback(q, row, docs, stats, raw["failure"])
    elif raw and raw.get("failure"):
        raw = None
    result = candidate(e, ds, q["id"], hyp, lang(ds), raw)
    if row.get("skip"):
        result["reason"] = row.get("skip") if not raw else result["reason"]
    return dict(id=q["id"], candidate=result, web=dict(counts), docs=docs, raw=raw)


def batch_sha(ds, lo, hi, data, cache):
    h = hashlib.sha256(f"ranked-documents={RANKED_DOCUMENT_LIMIT}\n".encode())
    for u in list(data)[lo:hi]:
        h.update(line(cache[u]).encode())
    for key in ("base", "ed"):
        name = identifier(ds, lo, hi, key)
        req = WEB / (name + ".req")
        h.update(req.read_bytes())
        if req.stat().st_size:
            h.update((WEB / (name + ".ans.gz")).read_bytes())
    return h.hexdigest()


def resolved(ds, lo, hi):
    return DX / "resolved" / (identifier(ds, lo, hi, "fifth") + ".jsonl")


def run(ds, lo, hi, workers):
    data = source(ds)
    cache = plans(ds, data)
    if not (0 <= lo < hi <= len(cache)):
        raise ValueError("Batch not ready")
    primary = replies(identifier(ds, lo, hi, "base"))
    additional = replies(identifier(ds, lo, hi, "ed"))
    sha = batch_sha(ds, lo, hi, data, cache)
    queue = list(data)[lo:hi]
    log = resolved(ds, lo, hi)
    log.parent.mkdir(exist_ok=True)
    with log.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.seek(0)
        seen = 0
        for r in map(json.loads, f):
            if r["id"] != queue[seen] or r["batch_sha"] != sha:
                raise ValueError("Unexpected cached row")
            seen += 1
        print(ds, lo, hi, "resume", seen, flush=True)
        counters = Counter()
        with ThreadPoolExecutor(workers) as pool:
            for start in range(seen, len(queue), 32):

                def call(u):
                    return resolve(ds, data[u], cache[u], primary, additional)

                for r in pool.map(call, queue[start : start + 32]):
                    f.write(line(dict(batch_sha=sha, **r)))
                    counters.update(r["web"])
                    c = r["candidate"]
                    counters["edits"] += c["reason"] == "edit"
                    counters["attested"] += c.get("verified_count", 0)
                    counters["with_prior"] += bool(c["public_prior"])
                    seen += 1
                f.flush()
                print(ds, lo, hi, seen, dict(counters), flush=True)
        print("complete", ds, lo, hi, seen, sha, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.pop("SSLKEYLOGFILE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=SIZES)
    p.add_argument("lo", type=int)
    p.add_argument("hi", type=int)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 13))
    run(**vars(p.parse_args()))
