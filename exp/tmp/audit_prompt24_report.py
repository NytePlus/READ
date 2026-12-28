# 实验目的：冻结每条提示的 24 份 DeepSeek 回复后，单独比较 25 处拼写与全文词错。
# System | Targets correct | Errors / 643 | Fallback
# prev20 |           14/25 |           23 |        0
# p53    |           18/25 |           21 |        0
# g11    |           16/25 |           21 |        0
# r46    |           16/25 |           25 |        0
"""Offline comparison only. No ASR rescoring, voting or per-item prompt selection."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import editdistance

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit_prompt24_generate import BASE, TRIALS, api, inputs, path_for
from audit_fifth_base import corpus_dir, language, wer
from audit_fifth_parse import parse
from audit_fifth_report import OTHER_SENSE, TARGETS, occurrence, write_csv
from audit_fifth_targets import wanted

REPORT = api.ROOT / "report"


def dump(name, records):
    fields = list(records[0])
    assert all(list(row) == fields for row in records)
    write_csv(REPORT / name, fields, [list(r.values()) for r in records])


def results(keys):
    items, qs = inputs()
    generations = {}
    for key in keys:
        path = path_for(key)
        raw = api.checked(path, qs)
        if len(raw) != len(items):
            raise ValueError(f"Incomplete trial {key}")
        generations[key] = raw, hashlib.sha256(path.read_bytes()).hexdigest()
    # Read held-out text only after checking every request and response.
    refs = {}
    for ds in api.SIZES:
        ids = {i["q"]["id"] for i in items if i["ds"] == ds}
        refs.update(wanted([corpus_dir(ds) / (ds + ".jsonl")], ids))
    summaries = []
    sentences = []
    positions = []
    before = {}
    for key, (raw, digest) in generations.items():
        sents = []
        pos = []
        for n, (q, item) in enumerate(zip(qs, items, strict=True), 1):
            uid = q["id"]
            ds = item["ds"]
            lang = language(ds)
            ref = refs[uid]["text"]
            row, _ = raw[uid]
            assert row["provider_model"] == "deepseek-v4.1-flash-1214"
            assert row["requests"] == 1 and row["searches"] == 0 and not row.get("reasoning_tokens")
            text, reason = parse(q["current"], row, lang)
            words = wer(ref, lang)
            edited = wer(text, lang)
            reply = wer(row["generated"], lang)
            ident = dict(prompt=key, number=n, dataset=ds)
            sents.append(
                dict(
                    **ident,
                    words=len(words),
                    errors=editdistance.eval(words, edited),
                    raw_errors=editdistance.eval(words, reply),
                    reason=reason,
                    finish=row["finish"],
                    input_tokens=row["input_tokens"],
                    output_tokens=row["output_tokens"],
                    id=uid,
                    current=q["current"],
                    generated=row["generated"],
                    edited=text,
                    reference=ref,
                    messages_sha256=row["hash"],
                )
            )
            for target in TARGETS:
                tokens = tuple(target.split())
                for j in range(len(words)):
                    if words[j : j + len(tokens)] != tokens:
                        continue
                    hit, form = occurrence(words, j, tokens, edited)
                    raw_hit, raw_form = occurrence(words, j, tokens, reply)
                    if key == BASE:
                        before[uid, j] = hit
                    pos.append(
                        dict(
                            **ident,
                            target=target,
                            pos=j,
                            other=OTHER_SENSE.get(uid, ""),
                            baseline=before[uid, j],
                            hit=hit,
                            raw_hit=raw_hit,
                            in_reply=int(
                                any(reply[p : p + len(tokens)] == tokens for p in range(len(reply)))
                            ),
                            form=form,
                            raw_form=raw_form,
                        )
                    )
        sentences.extend(sents)
        positions.extend(pos)
        count = sum(x["words"] for x in sents)
        assert (len(sents), len(pos), count) == (24, 25, 643)
        errors = sum(x["errors"] for x in sents)
        score = dict(
            prompt=key,
            chars=len(api.PROMPTS[key]),
            sentences=len(sents),
            positions=len(pos),
            words=count,
            hits=sum(p["hit"] for p in pos),
            raw_hits=sum(p["raw_hit"] for p in pos),
            mentions=sum(p["in_reply"] for p in pos),
            types=len({p["target"] for p in pos if p["hit"]}),
            fixes=sum(p["hit"] > p["baseline"] for p in pos),
            losses=sum(p["hit"] < p["baseline"] for p in pos),
            errors=errors,
            wer=f"{100 * errors / count:.4f}",
            raw_errors=sum(x["raw_errors"] for x in sents),
            fallback=sum(x["reason"] not in ("edit", "same") for x in sents),
            input_tokens=sum(x["input_tokens"] for x in sents),
            output_tokens=sum(x["output_tokens"] for x in sents),
            sha256=digest,
        )
        assert score["hits"] == sum(before.values()) + score["fixes"] - score["losses"]
        if key == BASE:
            expected = {"prev20": (14, 23, 0), "p53": (18, 21, 0), "g11": (16, 21, 0)}
            assert (score["hits"], score["errors"], score["fallback"]) == expected[BASE]
        summaries.append(score)
    summaries.sort(key=lambda r: (-r["hits"], r["errors"], r["fallback"], r["chars"], r["prompt"]))
    return summaries, sentences, positions


def by_target(summary, details, hits):
    """Account for already-correct words and show per-position recovery across complete runs."""
    best = next(r["prompt"] for r in summary if r["prompt"] != BASE)
    inputs = {s["number"]: s for s in details if s["prompt"] == BASE}
    out = []
    for h in hits:
        if h["prompt"] != BASE:
            continue
        s = inputs[h["number"]]
        lang = language(h["dataset"])
        matched, _ = occurrence(
            wer(s["reference"], lang), h["pos"], tuple(h["target"].split()), wer(s["current"], lang)
        )
        trials = {
            r["prompt"]: r
            for r in hits
            if r["number"] == h["number"] and r["pos"] == h["pos"] and r["prompt"] != BASE
        }
        assert len(trials) == len(summary) - 1
        assert all(r["target"] == h["target"] for r in trials.values())
        out.append(
            dict(
                number=h["number"],
                dataset=h["dataset"],
                target=h["target"],
                pos=h["pos"],
                input_hit=matched,
                control_hit=h["hit"],
                selected=best,
                selected_hit=trials[best]["hit"],
                trials=len(trials),
                correct=sum(r["hit"] for r in trials.values()),
                mentioned=sum(r["in_reply"] for r in trials.values()),
            )
        )
    assert len(out) == 25 and sum(x["input_hit"] for x in out) == 5
    assert sum(x["selected_hit"] for x in out) == next(r["hits"] for r in summary if r["prompt"] == best)
    return out


def main():
    if not __debug__ or "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ:
        sys.exit("Use an offline session with assertions enabled")
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="*", default=list(TRIALS))
    args = parser.parse_args()
    if not set(args.keys) <= TRIALS.keys() or len(args.keys) != len(set(args.keys)):
        parser.error("Unknown or duplicate key")
    summary, details, hits = results([BASE, *args.keys])
    REPORT.mkdir(exist_ok=True)
    if api.ROOT.name == "context24-recall":
        dump("by-target.csv", by_target(summary, details, hits))
    dump("summary.csv", summary)
    dump("sentences.csv", details)
    dump("positions.csv", hits)
    dump("hits.csv", [{k: v for k, v in x.items() if not k.endswith("form")} for x in hits])
    dump(
        "errors.csv",
        [
            {
                k: x[k]
                for k in (
                    "prompt",
                    "number",
                    "dataset",
                    "words",
                    "errors",
                    "raw_errors",
                    "reason",
                    "finish",
                )
            }
            for x in details
        ],
    )
    for r in summary:
        pos = [p for p in hits if p["prompt"] == r["prompt"]]
        gains = [p["number"] for p in pos if p["hit"] > p["baseline"]]
        lost = [p["number"] for p in pos if p["hit"] < p["baseline"]]
        print(
            r["prompt"],
            r["hits"],
            "raw",
            r["raw_hits"],
            "err",
            r["errors"],
            "fallback",
            r["fallback"],
            "+",
            gains,
            "-",
            lost,
        )


if __name__ == "__main__":
    main()
