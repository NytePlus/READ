# 实验目的：用生产检索接口离线复核真实工具记录、短语来源、候选变更和提交给 GPU 的文本。
# Records | Direct drafts | Calls accepted | Evidence checks | Confirmed
#      24 |            24 |             23 |              12 |        11
"""Rebuild the retrieval index and verify each cached model edit without an API key."""

import csv
import json
from collections import Counter

from audit_verify24 import DIRECT, ROOT, inputs
from model.backends.public_postedit import DRAFT_PROMPT, PublicPostEditor
from model.backends.spelling import apply_edits, authorized_edits, grams, link_sources
from model.backends.llm_postedit import DeepSeekPostEditor
from eval.postedit import parse


def read(path):
    return json.loads(path.read_bytes())


def validate():
    assert DIRECT == DRAFT_PROMPT
    fixed = ROOT.parent / "ground24"
    public = ROOT.parent / "word24"
    archive = {x["id"]: x for x in map(json.loads, (ROOT / "searches.jsonl").read_text().splitlines())}
    fragments = read(ROOT / "matches.json")
    scores = {
        r["id"]: r
        for f in (ROOT / "word/score").glob("*.jsonl")
        for r in map(json.loads, f.read_text().splitlines())
    }
    assert scores.keys() == archive.keys()
    totals = Counter()
    details = []
    for i, (ds, q, draft) in enumerate(inputs(), 1):
        uid, hyp, hyp2 = q["id"], q["current"], draft["generated"]
        dp = fixed / "requests" / uid
        record = read(dp / "plan.json")
        plan = record["plan"]
        editor = DeepSeekPostEditor(history=q["history"], web="check")
        assert record["fingerprint"] == editor.fingerprint(hyp)
        key = read(dp / "outputs.json")["hit_key"]
        data = dict(archive[uid])
        if key:
            data["general"] = read(fixed / "hits" / (key + ".json"))
        if uid in fragments:
            doc = data["archive"]["hits"][0]
            assert fragments[uid]["url"] == doc["url"]
            doc["fragments"] = fragments[uid]["fragments"]

        def lookup(query, scope):
            assert query == data[scope]["query"], (i, scope)
            return data[scope]["hits"]

        client = PublicPostEditor(history=q["history"], lookup=lookup, provider_id="web-snapshot-v1")
        docs, calls, failures = client.retrieve(hyp, hyp2, plan)
        assert not failures and calls == len(data) - 1, (i, calls, failures)
        folder = public / "requests" / uid
        proof = read(folder / "proof.json")
        assert proof["evidence"] == docs, i
        links = link_sources(hyp, hyp2, docs)
        for doc in docs:
            assert not grams(doc["title"] + " " + doc["snippet"]) & (grams(hyp) | grams(hyp2))
        row = read(folder / "outputs.json")
        raw = row["verify"]
        assert row["direct"] == draft
        assert raw["requested_model"] == draft["requested_model"] == "deepseek-flash"
        assert raw["requests"] == 2 + int(bool(links))
        edits = authorized_edits(hyp, hyp2, links, raw["verified"])
        assert edits == raw["verified"]
        assert apply_edits(hyp, hyp2, edits) == raw["generated"], i
        text, status = parse(hyp, raw, "en")
        assert text == scores[uid]["edited"] and status == scores[uid]["reason"], i
        totals.update(
            dict(
                inputs=1,
                searches=calls,
                native=int(bool(key)),
                verifier=int(bool(links)),
                accepted=int(bool(edits)),
                fragments=int(uid in fragments),
            )
        )
        lookup_info = plan.get("lookup", {})
        details.append(
            dict(
                number=i,
                id=uid,
                kind=lookup_info.get("kind", "phrase-only"),
                cue=lookup_info.get("cue", ""),
                query=lookup_info.get("query", ""),
                phrase=proof["phrase"],
                checked=" ".join(links),
                verified=" ".join(f"{old}→{new}" for old, new in edits.items()),
                source=" | ".join(x["url"] for x in links.values()),
                engine=raw.get("verification_model", ""),
            )
        )
    print(totals)
    with (ROOT / "trace.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=list(details[0]))
        out.writeheader()
        out.writerows(details)


if __name__ == "__main__":
    validate()
