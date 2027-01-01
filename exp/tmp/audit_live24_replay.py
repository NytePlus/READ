# 实验目的：用冻结的真实调用逐句核对公开第五路入口的查询、证据和转写，不重发请求。
# Utterances | logical searches | public book pairs | post-edit matches
#         24 |              119 |                66 | 24
"""Verify each request against the snapshot before using its cached reply."""

import hashlib
import json
from unittest.mock import patch

from audit_live24 import LIVE, prepare, read
from audit_live24_enrich import Sources
from audit_verify24 import DIRECT

from exp.postedit import candidate
from model.backends import grounded_postedit as gp
from model.backends.llm_postedit import DeepSeekPostEditor
from model.backends.public_sources import prefixes
from model.backends.source_number import NUMBER_PROMPT, inflection
from model.backends.spelling import grams, link_sources


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def compare(item, snap, *, chapter=False):
    n, ds, q, draft, checker, plan = item
    uid, hyp = q["id"], q["current"]
    recorded = read(LIVE / "plans" / f"{n}.json")
    alt = recorded["plan"]
    proof = read(snap.root / "single/requests" / uid / "proof.json")
    output = read(snap.root / "single/requests" / uid / "output.json")
    final = read(snap.root / "number/requests" / uid / "output.json")
    asked = []
    fetched = []

    def lookup(query, scope):
        assert scope not in asked
        asked.append(scope)
        rows = snap.extra if scope.startswith("source_") else snap.base
        if scope in ("edition", "term"):
            rows = snap.editions
        row = rows[n, scope.removeprefix("source_")]
        assert query == row["query"]
        return row["hits"]

    def excerpts(url, stems):
        assert stems == prefixes(plan, alt)
        fetched.append((n, url))
        return snap.library[n, url]

    editor = gp.GroundedPostEditor(
        history=q["history"],
        lookup=lookup,
        read_fragments=excerpts,
        provider_id="replay",
        save_public_prior=True,
        save_chapter_sources=chapter,
        distinct_excerpts=snap.distinct,
        edition_retry=hasattr(snap, "editions"),
    )

    def direct(self, current):
        assert self.system_prompt == DIRECT and self.history == q["history"] and hyp == current
        return draft

    def planned(self, current):
        assert current == hyp
        if self.system_prompt == gp.SOURCE_CHECK:
            assert self.fingerprint(hyp) == recorded["key"]
            return alt
        assert self.fingerprint(hyp) == checker.fingerprint(hyp)
        return plan

    def edits(self, current, d, p, docs, *, extract, citation_only, eligible):
        assert current == hyp and p == plan and d == draft
        assert extract and citation_only and docs == proof["evidence"]
        links = {k: v for k, v in link_sources(hyp, d["generated"], docs).items() if k in eligible}
        assert links == proof["links"]
        assert digest([self.fingerprint(hyp), d, p, links, "extract-v1"]) == output["row_hash"]
        assert read(LIVE / "verified" / (output["row_hash"] + ".json")) == output["raw"]
        for doc in docs:
            assert not grams(doc["title"] + " " + doc["snippet"]) & (grams(hyp) | grams(d["generated"]))
        return dict(output["raw"])

    def number(text, docs, env):
        request = inflection(text, docs)
        assert digest([NUMBER_PROMPT, request, output["row_hash"]]) == final["row_hash"]
        assert bool(request) == bool(final["meta"])
        if request and final["meta"]["accepted"]:
            (start, end), term, _ = request
            return text[:start] + term + text[end:], final["meta"]
        return text, final["meta"]

    with (
        patch.object(DeepSeekPostEditor, "generate", direct),
        patch.object(DeepSeekPostEditor, "plan", planned),
        patch.object(DeepSeekPostEditor, "verify_edits", edits),
        patch.object(gp, "check_number", number),
    ):
        raw = editor.generate(hyp)
        row = candidate(editor, ds, uid, hyp, "en", raw)
    assert row["texts"] == [final["text"]] and row["reason"] == final["reason"]
    if not chapter:
        assert row["public_prior"] == gp.passages(proof["evidence"], proof["links"])
    assert not raw["failed_searches"] and len(asked) == raw["searches"]
    return len(asked), fetched, row


if __name__ == "__main__":
    snap = Sources("single")
    data = [compare(x, snap) for x in prepare()]
    assert len(data) == 24 and sum(x[0] for x in data) == 119
    books = [k for _, urls, _ in data for k in urls]
    assert len(books) == len(set(books)) and set(books) == set(snap.library)
    print(
        "matched",
        len(data),
        "queries",
        sum(x[0] for x in data),
        "books",
        len(books),
        "flash requests",
        sum(r["requests"] for _, _, r in data),
    )
