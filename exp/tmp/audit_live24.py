# 实验目的：固定 Flash 前文、初稿和查询，检查联网检索对第五路的增益，生成阶段不读取参考或目标。
# Sentences | Model lookups | Archive | General | Phrase
#        24 |            23 |      24 |      23 |     24
"""Replay a public search bridge, never a hand-picked response or a candidate list."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from audit_verify24 import ROOT, inputs, store
from eval.postedit import parse
from model.backends.llm_postedit import DeepSeekPostEditor, PostEditError
from model.backends.public_postedit import PublicPostEditor
from model.backends.spelling import link_sources

LIVE = ROOT.parent / "live24"


def read(path):
    return json.loads(path.read_bytes())


def prepare():
    for n, (ds, q, draft) in enumerate(inputs(), 1):
        record = read(ROOT.parent / "ground24/requests" / q["id"] / "plan.json")
        check = DeepSeekPostEditor(history=q["history"], web="check")
        assert record["fingerprint"] == check.fingerprint(q["current"])
        yield n, ds, q, draft, check, record["plan"]


def public_queries():
    tasks = []
    for n, _, q, draft, _, plan in prepare():
        fields = []

        def client(query, scope):
            fields.append([query, scope])
            return []

        p = PublicPostEditor(history=q["history"], lookup=client, provider_id="plan-only")
        p.retrieve(q["current"], draft["generated"], plan)
        tasks.append(dict(n=n, queries=fields))
    assert len(tasks) == 24 and sum(len(r["queries"]) for r in tasks) == 71
    store(LIVE / "queries.json", tasks)


def fetch_rows(path):
    values = {}
    for row in map(json.loads, path.read_text().splitlines()):
        key = row["n"], row["scope"]
        assert key not in values and row["at"] and row["provider"].startswith("ddgs-")
        values[key] = row
    return values


def verify(item, *, sources, dest, name, extra):
    n, ds, q, draft, check, plan = item
    uid = q["id"]
    hyp = q["current"]
    calls = []

    def lookup(query, scope):
        row = sources[n, scope]
        assert row["query"] == query
        calls.append(row)
        return row["hits"]

    live_editor = PublicPostEditor(history=q["history"], lookup=lookup, provider_id=name)
    docs, count, failures = live_editor.retrieve(hyp, draft["generated"], plan)
    assert not failures and count == len(calls)
    if extra:
        docs = extra(item, docs)
    links = link_sources(hyp, draft["generated"], docs)
    eligible = None
    if name in ("focused", "single"):
        from model.backends.public_sources import grounded_cues

        eligible = grounded_cues(hyp, draft["generated"], plan, docs, precise=name == "single")
        links = {k: v for k, v in links.items() if k in eligible}
    proof = dict(number=n, id=uid, dataset=ds, evidence=docs, calls=calls, links=links)
    folder = dest / "requests" / uid
    folder.mkdir(parents=True, exist_ok=True)
    store(folder / "proof.json", proof)
    policy = {
        "source": "source-v1",
        "books": "source-v1",
        "attest": "attest-v2",
        "extract": "extract-v1",
        "focused": "extract-v1",
        "single": "extract-v1",
    }.get(name, "word-v1")
    signature = [check.fingerprint(hyp), draft, plan, links, policy]
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache = LIVE / "verified" / (key + ".json")
    with cache.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists():
            for delay in (0, 3, 9, 20):
                time.sleep(delay)
                try:
                    result = check.verify_edits(
                        hyp,
                        draft,
                        plan,
                        docs,
                        extract=True,
                        source_check=policy in ("source-v1", "attest-v2"),
                        citation_only=policy == "extract-v1",
                        eligible=eligible,
                    )
                    assert result["requested_model"] == "deepseek-flash"
                    store(cache, result)
                    break
                except PostEditError as error:
                    if delay == 20 or not str(error).startswith(
                        ("API HTTP 5", "API HTTP 429", "Gateway failure")
                    ):
                        raise
        result = read(cache)
    text, reason = parse(hyp, result, "en")
    record = dict(id=uid, dataset=ds, text=text, reason=reason, row_hash=key)
    store(folder / "output.json", dict(record, raw=result))
    print(
        n,
        "hits",
        sum(bool(r["hits"]) for r in calls),
        "links",
        len(links),
        "edits",
        len(result["verified"]),
        flush=True,
    )
    return record


def run(name, paths, extra=None):
    sources = {}
    for path in paths:
        fetched = fetch_rows(path)
        if sources:
            assert fetched.keys() == {k for k, row in sources.items() if not row["hits"]}
            assert all(row["query"] == sources[k]["query"] for k, row in fetched.items())
        sources.update(fetched)
    assert len(sources) == 71
    dest = LIVE / name
    (LIVE / "verified").mkdir(exist_ok=True)
    data = list(prepare())
    with ThreadPoolExecutor(4) as pool:
        records = list(
            pool.map(lambda i: verify(i, sources=sources, dest=dest, name=name, extra=extra), data)
        )
    assert len(records) == 24
    store(dest / "candidates.json", records)
    print(name, len(records), "frozen", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("searches", nargs="*", type=Path)
    args = parser.parse_args()
    if args.name == "plan":
        public_queries()
    else:
        run(args.name, args.searches)
