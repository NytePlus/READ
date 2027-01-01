# 实验目的：把 Flash 的直接校稿和模型检索请求接到公开来源检索，匿名测试序号仅用于离线关联。
# Inputs | Primary queries | Public phrase queries
#     24 |              23 |                    24
"""Offline evidence validation precedes generation. No labels or raw ASR streams."""

import argparse
import json
import os
import resource
import time
from concurrent.futures import ThreadPoolExecutor

from audit_verify24 import ROOT, inputs, store
from model.backends.spelling import evidence, phrase_query, focus
from model.backends.llm_postedit import DeepSeekPostEditor, PostEditError


def read(path):
    return json.loads(path.read_bytes())


def collect():
    prior = ROOT.parent / "ground24"
    web = {x["id"]: x for x in map(json.loads, (ROOT / "searches.jsonl").read_text().splitlines())}
    more = read(ROOT / "matches.json")
    assert len(web) == 24
    for ds, q, direct in inputs():
        uid = q["id"]
        d = (
            ROOT.parent
            / (
                "word24"
                if args.extract
                else "spell24"
                if args.edits
                else "focus24"
                if args.focused
                else "rank24"
            )
            / "requests"
            / uid
        )
        plan = read(prior / "requests" / uid / "plan.json")["plan"]
        text, draft = q["current"], direct["generated"]
        phr = phrase_query(text, draft)
        arc, additional = web[uid]["archive"], web[uid]["phrase"]
        base = read(prior / "requests" / uid / "outputs.json")
        primary = read(prior / "hits" / (base["hit_key"] + ".json")) if base["hit_key"] else None
        if primary:
            assert primary["query"] == plan["lookup"]["query"]
        assert arc["query"] == (primary["query"] if primary else phr), (uid, arc["query"], phr)
        assert additional["query"] == phr, (uid, additional["query"], phr)
        hits = arc["hits"] + (primary["hits"] if primary else []) + additional["hits"]
        if uid in more:
            matched = more[uid]
            doc = arc["hits"][0]
            assert matched["url"] == doc["url"]
            hits += [dict(doc, snippet=s) for s in matched["fragments"]]
        selected = evidence(text, draft, q["history"], hits)
        if args.focused:
            selected = focus(text, draft, selected)
        editor = DeepSeekPostEditor(web="check", history=q["history"])
        assert editor.fingerprint(text) == read(prior / "requests" / uid / "plan.json")["fingerprint"]
        store(d / "proof.json", dict(phrase=phr, lookup=plan.get("lookup"), evidence=selected))
        yield ds, q, d, editor, direct, plan, selected


def finish(task):
    ds, q, d, editor, direct, plan, selected = task
    dest = d / "outputs.json"
    if dest.exists():
        assert read(dest)["direct"] == direct
        return
    for delay in (0, 3, 8, 20):
        time.sleep(delay)
        try:
            if args.edits or args.extract:
                raw = editor.verify_edits(q["current"], direct, plan, selected, extract=args.extract)
            else:
                raw = editor.integrate(q["current"], direct, plan, selected, focused=args.focused)
            assert raw["provider_model"].startswith("deepseek-v4.1-flash")
            store(dest, dict(id=q["id"], dataset=ds, direct=direct, verify=raw))
            return
        except PostEditError as exc:
            if delay == 20 or not str(exc).startswith(("API HTTP 5", "API HTTP 429", "Gateway failure")):
                raise
            print("transport retry", q["id"], exc)


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolve", action="store_true")
    parser.add_argument("--focused", action="store_true")
    parser.add_argument("--edits", action="store_true")
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    work = list(collect())
    print("ready", len(work))
    if args.resolve:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(finish, work))
        print("done", len(work))
