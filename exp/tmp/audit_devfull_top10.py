# 实验目的：固定 DDGS 的原始响应、五路候选和 READ 代价，对比筛选前保留 5 条和 10 条网页的复选结果。
# DDGS plan  | Changed prompts | Hits 5 → 10 | Word errors 5 → 10 (643 words)
# Fresh      |           11/24 |     20 → 21 |             19 → 18
# Archived   |            7/24 |     23 → 24 |             16 → 15
"""Replay the same search cache. Keep all experiments separate from the original five-document run."""

import argparse
import hashlib
import os
from collections import Counter
from unittest.mock import patch

from audit_devfull_evidence import ENGINE, PROVIDER, collect, replies
from audit_devfull_plan import DX, editor
from audit_devfull_repeat import cases
from audit_devfull_repeat_score import persist
from audit_fifth_base import LM, rows, sha
from audit_short24 import SIZES

from exp.chapter_sources import citations
from model.backends import spelling
from model.backends.chapter_sources import citation
from model.backends.live_search import archive_host
from model.backends.public_sources import grounded_cues
from model.backends.source_number import inflection
from model.probability.bayes05 import context, validate_checkpoint

OUT = DX / "rank10"


def material(q, plan, primary, extra):
    retry, docs, stats, counts = collect(q["ds"], q, plan, primary, extra)
    hyp, draft = q["hyp"], plan["draft"]["generated"]
    allowed = grounded_cues(hyp, draft, plan["spell"], docs)
    links = {k: d for k, d in spelling.link_sources(hyp, draft, docs).items() if k in allowed}
    if any(archive_host(d["site"]) for d in links.values()):
        stats["chapter"]["stems"] = []
    prior = citation(docs, links, stats["fallback_title"])
    return prior, docs, (retry, links, stats["chapter"], counts)


def prepare():
    # Only this audit accepts the old fingerprint, after verifying its exact origin and inputs.
    primary, extra = replies("repeat25-base"), replies("repeat25-ed")
    records = rows(DX / "resolved" / "candidates.jsonl")
    source = {}
    counts = Counter()
    for q, plan in cases():
        u = q["id"]
        item = records[u]
        selected = item["candidate"]
        assert selected["id"] == u and selected["search_provider"] == PROVIDER
        assert selected["request_sha256"] == editor(q, provider_id=PROVIDER).plan_fingerprint(q["hyp"])
        with patch.object(spelling, "RANKED_DOCUMENT_LIMIT", 5):
            prior, before, checks = material(q, plan, primary, extra)
        assert before == item["docs"] and checks[3] == item["web"] and len(before) <= 5
        assert prior == selected["public_prior"] and checks[2] == selected["chapter"]
        updated, after, new_checks = material(q, plan, primary, extra)
        # Keep the Flash result frozen only when its actual verification inputs are unchanged.
        assert checks == new_checks and len(after) <= 10, u
        assert not item["raw"]["number_checked"] and not inflection(item["raw"]["generated"], after)
        assert u not in source
        source[u] = (q, updated, len(after))
        counts.update(sentences=1, more_than_five=int(len(after) > 5))
    outputs = []
    for ds, n in SIZES.items():
        chosen = rows(DX / "final" / (ds + ".jsonl"))
        data = {u: source[u][0]["hyp"] for u in chosen}
        assert len(chosen) == n
        quotes = citations(ds, data, chosen, DX / "chapter" / "books.jsonl")
        old = rows(DX / "run" / "final" / ds / "contexts.jsonl")
        for u, item in chosen.items():
            assert item == records[u]["candidate"]
            q, updated, kept = source[u]
            assert q["ds"] == ds and old[u]["passage"] == (quotes.get(u) or item["public_prior"])
            prompt = context(q["history"], old[u]["passage"])
            assert prompt == old[u]["text"]
            new = context(q["history"], quotes.get(u) or updated)
            counts.update(changed=int(prompt != new))
            outputs.append(dict(id=u, old=prompt, new=new, kept=kept))
    assert len(outputs) == len(source) == len(records) == 24
    persist(OUT / "contexts.jsonl", outputs)
    print("contexts", DX.parent.name, dict(counts))


def dataset(ds):
    name = ds + ".jsonl"
    saved = DX / "final" / name
    candidates, digest = rows(saved), sha(saved)
    acoustic = rows(DX / "acoustic" / "final" / "score" / name)
    baseline = rows(DX / "run" / "final" / ds / "result.jsonl")
    assert acoustic.keys() == baseline.keys() == candidates.keys() and len(acoustic) == SIZES[ds]
    for u, row in acoustic.items():
        assert row["row_hash"] == digest and row["edited"] == candidates[u]["texts"][0]
    return acoustic, baseline


def score_pair():
    from exp.reflect_bayes05 import score
    from model.probability.segment_prior import SegmentPrior

    prior = SegmentPrior(str(LM))
    validate_checkpoint(prior.model.config)
    prompts = rows(OUT / "contexts.jsonl")
    complete = []
    for ds in SIZES:
        acoustic, baseline = dataset(ds)
        for u, row in acoustic.items():
            seq = row["fifth"] or row["placebo"]
            control = score(prior, seq, prompts[u]["old"])
            for key in ("texts", "context_sha256", "weight", "segments"):
                assert control[key] == baseline[u][key], (u, key)
            trial = score(prior, seq, prompts[u]["new"])
            complete.append(dict(id=u, **trial))
    assert len(complete) == len(prompts) == 24
    persist(OUT / "result.jsonl", complete)
    print("exact baseline and new predictions", DX.parent.name, len(complete))


def evaluate():
    from audit_devfull_repeat_eval import selected
    from audit_verify24_eval import assess, references

    results = rows(OUT / "result.jsonl")
    prompts = rows(OUT / "contexts.jsonl")
    frozen = {}
    for ds in SIZES:
        acoustic, baseline = dataset(ds)
        for u, row in acoustic.items():
            assert results[u]["context_sha256"] == hashlib.sha256(prompts[u]["new"].encode()).hexdigest()
            frozen[u] = [selected(row, pred[u]) for pred in (baseline, results)]
    assert len(frozen) == len(results) == 24
    totals = [Counter(), Counter()]
    positions = []
    for sent, ref, pos in references():
        u = sent["id"]
        answers = []
        for i, pred in enumerate(frozen[u]):
            err, ok = assess(pred, ref, pos)
            totals[i].update(errors=err, units=len(ref), hits=sum(x[0] for x in ok), total=len(pos))
            answers.append(ok)
        for (j, words), before, after in zip(pos, *answers, strict=True):
            row = dict(
                number=int(sent["number"]), position=j, target=" ".join(words), before=before, after=after
            )
            positions.append(row)
            if before != after or not after[0]:
                print("position", row)
    for k, count in zip((5, 10), totals, strict=True):
        assert count["total"] == 25 and count["units"] == 643
        print(DX.parent.name, k, dict(count), "WER", round(100 * count["errors"] / count["units"], 4))
    persist(OUT / "positions.jsonl", positions)


def render():
    """Pair the frozen paths with their new contexts after both decodes have finished."""
    from audit_bayes05_demo import PRIVATE, read, write_page
    from model.backends.llm_postedit import CHECK_PROMPT
    from model.backends.public_sources import SOURCE_CHECK

    archive = read(PRIVATE / "playback.json")
    prompts = archive["prompts"]
    # Only offline playback uses the recorded instructions to validate the frozen tool plans.
    with (
        patch("model.backends.llm_postedit.CHECK_PROMPT", prompts["check"]),
        patch("model.backends.grounded_postedit.SOURCE_CHECK", prompts["source"]),
    ):
        entries, paths = replay_entries(archive)
    payload = dict(entries=entries, prompts=prompts, searches=sum(len(r["calls"]) for r in entries))
    full = dict(
        paired=True, primaryLabel="DDGS · 前 10 条", label="DDGS · 前 5 条", prompts=prompts, cases=paths
    )
    write_page("replay.html", OUT / f"table2_{DX.parent.name}_rank10_demo.html", dict(payload, full=full))

    if DX.parent.name == "oldplan":
        # The main page shows only the search clauses of the original two instructions.
        short = dict(check=CHECK_PROMPT, source=SOURCE_CHECK)
        assert all(prompts[k].startswith(v.removesuffix("。")) for k, v in short.items())
        assert all(r["provider"] == "DDGS" for r in entries)
        write_page("replay.html", OUT / "table2_chatgpt_demo.html", dict(payload, prompts=prompts | short))


def replay_entries(archive):
    from audit_bayes05_demo import read, safe, stages, verbatim
    from audit_devfull_demo import position
    from model.backends.grounded_postedit import passages

    paths = read(DX / "report" / "paths.json")
    predictions = rows(OUT / "result.jsonl")
    prompts = rows(OUT / "contexts.jsonl")
    primary, extra = replies("repeat25-base"), replies("repeat25-ed")
    entries = []
    for original, old, (q, plan) in zip(archive["entries"], paths, cases(), strict=True):
        u = q["id"]
        assert u == original["id"] == old["id"] and q["history"] == old["history"]
        trial = predictions[u]
        prompt = prompts[u]["new"]
        assert old["context"]["text"] == prompts[u]["old"]
        assert trial["context_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
        prior, docs, (_, links, _, _) = material(q, plan, primary, extra)
        assert old["verification"] == {k: safe(d, True) for k, d in links.items()}
        assert context(q["history"], old["quote"] or prior) == prompt
        public = list(links.values()) or [d for d in docs if archive_host(d["site"])]
        fallback = prior if not public and prior != passages(docs, {}) else ""
        display = [] if old["quote"] or fallback else public or docs
        trace = []
        for src, chosen in zip(old["segments"], trial["segments"], strict=True):
            assert src["reads"] == chosen["reads"]
            trace.append(dict(texts=src["texts"], **chosen))
        output = trial["texts"][0]
        texts = [old["current"], old["initial"], old["flash"], output]
        markers = []
        for m in original["markers"]:
            pts = stages(original, m, *texts[1:])
            words = [verbatim(t, j["excerpt"]) for t, j in zip(texts, pts, strict=True)]
            index = position(trace, output, original["reference"], m)
            markers.append(dict(target=m["target"], stages=words, segment=index))
        item = dict(
            old,
            audio=original["audio"],
            text=output,
            segments=trace,
            markers=markers,
            priorDocs=[safe(d, True) for d in display],
            bookTitle=fallback,
            units=trial["context_units"],
            tokens=trial["context_tokens"],
            context=dict(old["context"], text=prompt),
        )
        entries.append(item)
    assert len(entries) == 24 and sum(len(r["markers"]) for r in entries) == 25
    return entries, paths


if __name__ == "__main__":
    os.umask(0o077)
    assert __debug__ and "GUXIAOYU_AISPEECH_AIP_KEY" not in os.environ
    assert ENGINE == "ddgs" and DX.parent.name in ("ddgs", "oldplan") and spelling.RANKED_DOCUMENT_LIMIT == 10
    commands = {"prepare": prepare, "score": score_pair, "evaluate": evaluate, "render": render}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=commands)
    commands[parser.parse_args().stage]()
