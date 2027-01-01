# 实验目的：在同一块 GPU 配对重算 24 句的直接第五路和检索第五路，严格复用五路 Bayes 入口。
# Paths             | Segments | Archive LM | Run-specific LM | History only
# SearXNG           |       89 |      21/25 |           16/25 |         7/25
# DDGS              |       89 |      22/25 |           20/25 |         7/25
# DDGS archive plan |       87 |      25/25 |           23/25 |         7/25
"""No reference or target input. Run acoustic replay and the canonical Bayes stage separately."""

import hashlib
import json
import os
import sys
from pathlib import Path

from audit_fifth_base import rows, sha, line
from audit_short24 import ROOT, SIZES

DX = Path(os.environ["DEVFULL"])


def acoustic():
    from audit_short24_score import Engine, score

    engine = Engine()
    for ds in SIZES:
        inputs = {u: q["hyp"] for u, q in rows(DX / "input" / (ds + ".jsonl")).items()}
        posts = {}
        for label in ("direct", "final"):
            path = DX / label / (ds + ".jsonl")
            digest = sha(path)
            dest = DX / "acoustic" / label
            dest.mkdir(exist_ok=True, parents=True)
            posts[dest] = {
                u: dict(id=u, text=r["texts"][0], row_hash=digest, reason=r["reason"])
                for u, r in rows(path).items()
            }
        score(engine, ds, inputs, posts)
        anchored = {}
        for dest, chosen in posts.items():
            for u, r in rows(dest / "score" / (ds + ".jsonl")).items():
                assert chosen[u]["text"] == r["edited"]
                assert anchored.setdefault(u, r["four"]) == r["four"]


def persist(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = "".join(map(line, records))
    if not path.exists():
        with path.open("x") as f:
            f.write(output)
    if path.read_text() != output:
        raise ValueError("Stale scoring output")


def bayes():
    from eval.postedit import stage_name
    from exp.chapter_sources import citations
    from exp.postedit_context import contexts
    from exp.reflect_bayes05 import parser, run, score
    from model.probability.bayes05 import context
    from model.probability.segment_prior import SegmentPrior

    weights = Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B"
    prior = SegmentPrior(str(weights))
    for ds in SIZES:
        file = DX / "input" / (ds + ".jsonl")
        data = {u: q["hyp"] for u, q in rows(file).items()}
        histories = contexts(ds, data, ROOT / "prior" / (ds + ".jsonl"), "prev20")
        cached = {}
        for label in ("direct", "final"):
            path = DX / label / (ds + ".jsonl")
            digest = sha(path)
            chosen = rows(path)
            inputs = rows(DX / "acoustic" / label / "score" / (ds + ".jsonl"))
            aligned = {}
            for uid, r in inputs.items():
                assert r["row_hash"] == digest and r["edited"] == chosen[uid]["texts"][0]
                aligned[uid] = r["fifth"] or r["placebo"]
            assert aligned.keys() == data.keys()
            root = DX / "run" / label
            dest = root / ds
            stage = stage_name("segments", DX / label, ds)
            persist(dest / (stage + ".0-of-1.jsonl"), [dict(id=u, segments=v) for u, v in aligned.items()])
            if label == "direct":
                control = []
                for uid, seq in aligned.items():
                    prompt = context(histories[uid][1], "")
                    result = score(prior, seq, prompt)
                    cached[uid] = (seq, result)
                    control.append(dict(id=uid, **result))
                persist(dest / "result.jsonl", control)
                continue
            cache = DX / "chapter" / "books.jsonl"
            options = parser().parse_args(
                [
                    "--dataset",
                    ds,
                    "--input",
                    str(file),
                    "--run-dir",
                    str(root),
                    "--llm-dir",
                    str(DX / label),
                    "--prior-transcripts",
                    str(ROOT / "prior" / (ds + ".jsonl")),
                    "--qwen-dir",
                    str(weights),
                    "--chapter-cache",
                    str(cache),
                    "--out",
                    str(dest / "result.jsonl"),
                ]
            )
            if not options.out.exists():
                run(options, prior)
            results = rows(options.out)
            assert results.keys() == data.keys()
            quotes = citations(ds, data, chosen, cache)
            prompts = []
            comparison = []
            for uid, r in results.items():
                passage = quotes.get(uid) or chosen[uid]["public_prior"]
                prompt = context(histories[uid][1], passage)
                assert hashlib.sha256(prompt.encode()).hexdigest() == r["context_sha256"]
                assert len(r["segments"]) == len(aligned[uid]) and r["weight"] == 2.5
                prompts.append(dict(id=uid, text=prompt, passage=passage, supplement=bool(quotes.get(uid))))
                seq, prior_only = cached[uid]
                if seq != aligned[uid]:
                    prior_only = score(prior, aligned[uid], context(histories[uid][1], ""))
                comparison.append(dict(id=uid, **prior_only))
            persist(dest / "contexts.jsonl", prompts)
            persist(dest / "history_only.jsonl", comparison)
            print(ds, len(results), "segments", sum(len(r["segments"]) for r in results.values()))


def cross():
    """Hold candidate paths or the complete LM prefill fixed on the same GPU."""
    from audit_live24 import LIVE
    from exp.postedit_context import contexts
    from exp.reflect_bayes05 import score
    from model.probability.bayes05 import context, validate_checkpoint
    from model.probability.segment_prior import SegmentPrior

    weights = Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B"
    prior = SegmentPrior(str(weights))
    validate_checkpoint(prior.model.config)
    for ds, n in SIZES.items():
        dirs = {"dev": LIVE / "rb05final" / "distinct4" / ds, "new": DX / "run" / "final" / ds}
        prompts = {
            "dev": json.loads((dirs["dev"] / "contexts.json").read_text()),
            "new": rows(dirs["new"] / "contexts.jsonl"),
        }
        if DX.parent.name == "ddgs" and (DX.parent.parent / "repeat25" / "cache" / "plans.jsonl").is_file():
            sx = DX.parent.parent / "repeat25"
            for frozen in ("cache/plans.jsonl", "input/" + ds + ".jsonl"):
                assert sha(sx / frozen) == sha(DX / frozen), frozen
            dirs["sx"] = sx / "run" / "final" / ds
            prompts["sx"] = rows(dirs["sx"] / "contexts.jsonl")
        data = {u: q["hyp"] for u, q in rows(DX / "input" / (ds + ".jsonl")).items()}
        histories = contexts(ds, data, ROOT / "prior" / (ds + ".jsonl"), "prev20")
        prompts["gt"] = {u: {"text": context(h[1], "")} for u, h in histories.items()}
        for label, dest in dirs.items():
            files = list(dest.glob("segments_llm_*.0-of-1.jsonl"))
            assert len(files) == 1
            seq = rows(files[0])
            anchor = rows(dest / "result.jsonl")
            assert len(data) == n and seq.keys() == anchor.keys() == data.keys()
            for tag, src in prompts.items():
                assert src.keys() == data.keys()
                predictions = []
                identical = 0
                for u in data:
                    result = score(prior, seq[u]["segments"], src[u]["text"])
                    if label == tag:
                        assert result["context_sha256"] == anchor[u]["context_sha256"]
                        assert result["texts"] == anchor[u]["texts"], (ds, label, u)
                        identical += result["segments"] == anchor[u]["segments"]
                    predictions.append(dict(id=u, **result))
                persist(DX / "cross" / (label + "_" + tag) / (ds + ".jsonl"), predictions)
                print(ds, label, tag, len(predictions), "exact_traces", identical if label == tag else "-")


def history_diagnostic():
    """Offline only. Keep the current five-way lattice unchanged in every comparison."""
    from audit_live24 import LIVE
    from audit_devfull_repeat import matched_contexts
    from exp.reflect_bayes05 import score
    from model.probability.bayes05 import UNIT, validate_checkpoint
    from model.probability.segment_prior import SegmentPrior

    weights = Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B"
    prior = SegmentPrior(str(weights))
    validate_checkpoint(prior.model.config)
    for ds, n in SIZES.items():
        original = json.loads((LIVE / "rb05final" / "distinct4" / ds / "contexts.json").read_text())
        saved = DX / "run" / "final" / ds
        fresh = rows(saved / "contexts.jsonl")
        lattice = rows(DX / "acoustic" / "final" / "score" / (ds + ".jsonl"))
        archive = rows(DX / "cross" / "new_dev" / (ds + ".jsonl"))
        live = rows(DX / "cross" / "new_new" / (ds + ".jsonl"))
        assert (
            len(fresh) == n
            and original.keys() == fresh.keys() == lattice.keys() == archive.keys() == live.keys()
        )
        records = []
        for u in fresh:
            old, now = original[u]["text"], fresh[u]["text"]
            seq = lattice[u]["fifth"] or lattice[u]["placebo"]
            traces = {}
            comparisons = {}
            for name, prompt in [("original", old), ("current", now), *matched_contexts(old, now)]:
                history, passage, _ = prompt.split("\n")
                if prompt not in traces:
                    traces[prompt] = score(prior, seq, prompt)
                result = traces[prompt]
                if name in ("original", "current"):
                    anchor = archive[u] if name == "original" else live[u]
                    assert result["texts"] == anchor["texts"] and result["segments"] == anchor["segments"]
                comparisons[name] = dict(
                    history=len(UNIT.findall(history)), evidence=len(UNIT.findall(passage)), **result
                )
            records.append(dict(id=u, conditions=comparisons))
        persist(DX / "history" / (ds + ".jsonl"), records)
        print(ds, len(records), "original predictions and costs verified")


if __name__ == "__main__":
    os.umask(0o077)
    assert __debug__ and "GUXIAOYU_AISPEECH_AIP_KEY" not in os.environ
    {"read": acoustic, "bayes": bayes, "cross": cross, "history": history_diagnostic}[sys.argv[1]]()
