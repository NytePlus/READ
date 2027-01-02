# 实验目的：把本次检索的真实输入、音频、公开来源和分段选择与原 Dev 同句回放并排保存。
# Playback pair               | Audio | Positions | External requests | Diagnosis panels
# SearXNG vs Dev              |    24 |        25 |                 0 |                0
# DDGS vs SearXNG             |    24 |        25 |                 0 |                0
# DDGS archive plan vs Dev    |    24 |        25 |                 0 |                0
"""Private inference playback. No evaluation labels or explanatory analysis in the page."""

import json
import os
from difflib import SequenceMatcher

from audit_bayes05_demo import PRIVATE, add_stages, fields, replay_data, safe, stages, verbatim, write_page
from audit_devfull_evidence import ENGINE, collect, digest, replies, task
from audit_devfull_plan import DX
from audit_devfull_repeat import cases
from audit_fifth_base import join, read, rows, wer
from audit_fifth_report import trace
from audit_short24 import SIZES

from exp.chapter_sources import project
from model.backends.chapter_sources import excerpt
from model.backends.live_search import archive_host
from model.backends.llm_postedit import CITE_PROMPT, EDIT_PROMPT
from model.backends.public_sources import grounded_cues
from model.backends.spelling import RANKED_DOCUMENT_LIMIT, link_sources


def position(seq, out, ref, marker):
    path = [s["texts"][s["index"]] for s in seq]
    assert join(path) == out
    tokens = wer(out, "en")
    _, indices = trace(wer(ref, "en"), tokens)
    i = marker["position"]
    index = indices[i]
    if index is None:
        index = next((n for n in indices[i:] if n is not None), len(tokens) - 1)
    for k in range(len(path)):
        if index < len(wer(join(path[: k + 1]), "en")):
            return k
    raise ValueError("Unable to locate keyword audio segment")


def linked_data(q, plan, resolved, base, extra):
    ds = q["ds"]
    draft = plan["draft"]["generated"]
    b, docs, stats, cnt = collect(ds, q, plan, base, extra)
    assert docs == resolved["docs"] and cnt == resolved["web"]
    calls = []
    for job, answers in [(task(ds, q, plan), base), (b, extra)]:
        if not job:
            continue
        items = answers[digest(job)]["results"]
        for role, query in job["calls"]:
            item = items[role]
            calls.append(
                dict(
                    at=item["at"],
                    scope=role,
                    query=query,
                    attempts=item.get("attempts"),
                    failed=item["status"] == "error",
                    hits=[safe(d) for d in item["hits"]],
                )
            )
    assert len(calls) == cnt["sent"]
    eligible = grounded_cues(q["hyp"], draft, plan["spell"], docs)
    links = {k: safe(d, True) for k, d in link_sources(q["hyp"], draft, docs).items() if k in eligible}
    raw = resolved["raw"]
    assert not raw["number_checked"]
    # An attested spelling can already match the draft, or delete a stray word.
    # Display only observed edits and keep the accepted spelling count separate.
    a, b = draft.split(), raw["generated"].split()
    changes = [
        [" ".join(a[i:j]), " ".join(b[k:m])]
        for op, i, j, k, m in SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
        if op != "equal"
    ]
    assert not changes or raw["verified_count"]
    public = list(links.values()) or [d for d in docs if archive_host(d["site"])]
    title = stats["fallback_title"] if not public else ""
    items = [] if title else public or docs
    return dict(
        provider="DDGS" if ENGINE == "ddgs" else "SearXNG",
        plans=[plan[k].get("lookup") for k in ("spell", "source")],
        calls=calls,
        verification=links,
        verified={},
        editedSpans=changes,
        attested=raw["verified_count"],
        initial=draft,
        flash=resolved["candidate"]["texts"][0],
        cite=CITE_PROMPT if len(links) == 1 else EDIT_PROMPT if links else "",
        priorDocs=[safe(d, True) for d in items[:RANKED_DOCUMENT_LIMIT]],
        bookTitle=title,
        quote="",
        quoteUrl="",
    )


def build():
    dev = read(PRIVATE / "playback.json")
    add_stages(dev)
    archived = replay_data(dev)
    base, extra = replies("repeat25-base"), replies("repeat25-ed")
    fifth = rows(DX / "resolved" / "candidates.jsonl")
    acoustic = rows(*(DX / "acoustic" / "final" / "score" / (ds + ".jsonl") for ds in SIZES))
    results = rows(*(DX / "run" / "final" / ds / "result.jsonl" for ds in SIZES))
    contexts = rows(*(DX / "run" / "final" / ds / "contexts.jsonl" for ds in SIZES))
    jobs = {
        u: items for ds in SIZES for u, items in project(ds, rows(DX / "final" / (ds + ".jsonl"))).items()
    }
    with (DX / "chapter" / "books.jsonl").open() as feed:
        books = {(j["url"], tuple(j["stems"])): j for j in map(json.loads, feed)}
    records = []
    original = []
    for old, live, (q, r) in zip(dev["entries"], archived["entries"], cases(), strict=True):
        u = q["id"]
        assert u == old["id"] == live["id"] and q["history"] == old["history"]
        res = results[u]
        seq = acoustic[u]["fifth"] or acoustic[u]["placebo"]
        trace_data = [dict(texts=s["texts"], **v) for s, v in zip(seq, res["segments"], strict=True)]
        point = fields(live, "number id dataset audio current large-v3 medium nemo omni history")
        point.update(linked_data(q, r, fifth[u], base, extra))
        if contexts[u]["supplement"]:
            quote, url = excerpt(q["hyp"], [books[j["url"], tuple(j["stems"])] for j in jobs[u]])
            assert quote == contexts[u]["passage"] and url
            point.update(quote=quote, quoteUrl=url)
        point.update(
            text=res["texts"][0],
            units=res["context_units"],
            tokens=res["context_tokens"],
            context=fields(contexts[u], "text supplement"),
            markers=[],
            segments=trace_data,
        )
        for marker in old["markers"]:
            texts = [point[k] for k in ("current", "initial", "flash", "text")]
            pts = stages(old, marker, *texts[1:])
            words = [verbatim(t, j["excerpt"]) for t, j in zip(texts, pts, strict=True)]
            k = position(trace_data, point["text"], old["reference"], marker)
            point["markers"].append(dict(target=marker["target"], stages=words, segment=k))
        records.append(point)
        original.append({k: v for k, v in live.items() if k != "audio"})
    assert len(records) == 24 and sum(len(r["markers"]) for r in records) == 25
    series = "oldplan" if DX.parent.name == "oldplan" else ENGINE
    filename = f"table2_{series}25_demo.html"
    label = "原 Dev · DDGS"
    paired = DX.parent.parent / "repeat25" / "report" / "paths.json"
    if ENGINE == "ddgs" and DX.parent.name == "ddgs" and paired.is_file():
        original = read(paired)

        def frozen(v):
            return [(j["scope"], j["query"]) for j in v["calls"] if j["scope"] not in {"edition", "term"}]

        for a, b in zip(records, original, strict=True):
            assert all(a[k] == b[k] for k in ("id", "current", "history", "initial", "plans"))
            assert frozen(a) == frozen(b)
        label = "对照 · SearXNG"
    paths = [{k: v for k, v in r.items() if k != "audio"} for r in records]
    (DX / "report" / "paths.json").write_text(json.dumps(paths, ensure_ascii=False))
    payload = dict(
        prompts=archived["prompts"],
        entries=records,
        searches=sum(len(r["calls"]) for r in records),
        full=dict(paired=True, label=label, prompts=archived["prompts"], cases=original),
    )
    write_page("replay.html", DX / "report" / filename, payload)


if __name__ == "__main__":
    os.umask(0o077)
    assert "GUXIAOYU_AISPEECH_AIP_KEY" not in os.environ
    build()
