# 实验目的：仅在五路决策落盘后引入参考文本，逐句核对 24 句 WER 与 25 处目标词。
# cn18 on 24 sentences | Four errors | Edited errors | Five errors | Hits / 25
# DeepSeek Flash       |          32 |            29 |          28 |         8
# Llama 3 8B Instruct  |          32 |            50 |          30 |         6
"""Report fixed-prompt paired trials. Never mix predictions from different prompts."""

import argparse
import re
from collections import Counter
from functools import lru_cache

import editdistance
from audit_fifth_base import SYSTEMS, corpus_dir, costs, language, pick, rows, wer
from audit_fifth_parse import parse
from audit_fifth_report import branch, target_hits, write_csv
from audit_fifth_targets import wanted
from audit_short24 import FILE, MODELS, PROMPTS, ROOT, SIZES, checked, cohort, configure, queries_for

METHODS = ("four", "placebo", "edited", "fifth")
OUTPUT = ROOT / "report"


def dump(name, records):
    fields = list(records[0])
    assert all(list(row) == fields for row in records)
    write_csv(OUTPUT / name, fields, [list(r.values()) for r in records])


@lru_cache
def controls(ds):
    ids = {r["q"]["id"] for r in cohort() if r["ds"] == ds}
    name = ds + ".jsonl"
    control = ROOT.parent / "paired-4090/llama24/score" / f"{ds}.0-of-1.jsonl"
    if not control.exists():
        control = ROOT.parent / "llama24/score" / control.name
    return (
        wanted([ROOT.parent / "base" / name], ids),
        wanted([corpus_dir(ds) / name], ids),
        wanted([control], ids),
    )


def decisions(ident, paths, lang):
    """Expose actual segment winners and rank. A correct spelling alone need not win."""
    for index, seg in enumerate(paths):
        texts, reads, losses = seg["texts"], seg["reads"], seg["losses"]
        values = costs(texts, reads, losses, lang)
        order = sorted(range(5), key=lambda i: (values[i], reads[i], texts[i]))
        best = order[0]
        assert best == pick(seg, losses, lang)
        yield dict(
            **ident,
            segment=index,
            start=seg["start"],
            end=seg["end"],
            winner=(*SYSTEMS, "edited")[best],
            rank=1 + order.index(4),
            difference=values[4] - values[best],
            selected=texts[best],
            candidate=texts[4],
            selected_cost=values[best],
            candidate_cost=values[4],
        )


def evaluate(key, model, items, confirmation=None):
    run = configure(model, key)
    if confirmation is not None and model == "llama" and key == confirmation[0]:
        run = confirmation[1] / run.name
    raw = checked(run / FILE, queries_for(items, key))
    paths = rows(*(run / "score" / (ds + ".jsonl") for ds in SIZES))
    assert paths.keys() == raw.keys() and len(paths) == 24
    sentences, occurrences, segments = [], [], []
    for index, r in enumerate(items, 1):
        ds, uid = r["ds"], r["q"]["id"]
        lang = language(ds)
        bases, refs, paired = controls(ds)
        z, truth, old = bases[uid], refs[uid]["text"], paired[uid]
        ref = wer(truth, lang)
        s = paths[uid]
        row, digest = raw[uid]
        assert z["hyp"] == r["q"]["current"]
        assert parse(z["hyp"], row, lang) == (s["edited"], s["reason"])
        assert s["row_hash"] == digest and s["diag"]["fresh"]
        if model == "deepseek":
            assert row["requests"] == 1 and row["searches"] == 0 and not row.get("reasoning_tokens")
        assert s["four"] == old["four"] and s["placebo"] == old["placebo"], (ds, index)
        hyp = dict(
            four=branch(s["four"], 4, lang)[0],
            placebo=branch(s["placebo"], 5, lang)[0],
            edited=s["edited"],
            fifth=branch(s["fifth"] or s["placebo"], 5, lang)[0],
        )
        words = {k: wer(v, lang) for k, v in hyp.items()}
        words.update({k: wer(t, lang) for k, t in zip(SYSTEMS, z["sources"], strict=True)})
        errors = {k + "_errors": editdistance.eval(ref, words[k]) for k in METHODS}
        ident = dict(prompt=key, model=model, number=index, dataset=ds)
        segments.extend(decisions(ident, s["fifth"] or s["placebo"], lang))
        hits = list(target_hits(ds, uid, ref, words))
        assert hits
        for h in hits:
            base = dict(**ident, target=h["target"], pos=h["index"], any4=h["any4"], other=h["other_sense"])
            for method in METHODS:
                base[method] = h["hits"][method]
                base[method + "_form"] = h["forms"][method]
            occurrences.append(base)
        sentences.append(
            dict(
                **ident,
                units=len(ref),
                **errors,
                reason=s["reason"],
                finish=row["finish"],
                han=int(bool(re.search(r"[\u4e00-\u9fff]", hyp["edited"]))),
                id=uid,
                reference=truth,
                original=z["hyp"],
                generated=row["generated"],
                **hyp,
                provider=row.get("provider_model", "Meta-Llama-3-8B-Instruct"),
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
            )
        )
    n = sum(s["units"] for s in sentences)
    assert (n, len(occurrences)) == (643, 25)
    out = dict(prompt=key, model=model, chars=len(PROMPTS[key]), sentences=len(sentences), words=n)
    for method in METHODS:
        e = sum(s[method + "_errors"] for s in sentences)
        hits = sum(h[method] for h in occurrences)
        out.update({method + "_errors": e, method + "_wer": f"{100 * e / n:.4f}", method + "_hits": hits})
        if method in ("four", "placebo"):
            assert (e, hits) == (32, 5)
    reasons = Counter(s["reason"] for s in sentences)
    out.update(
        edits=reasons["edit"],
        han=sum(s["han"] for s in sentences),
        cutoffs=reasons["cutoff"],
        wrappers=reasons["wrapper"],
        fallback=24 - reasons["edit"] - reasons["same"],
        better=sum(s["fifth_errors"] < s["four_errors"] for s in sentences),
        worse=sum(s["fifth_errors"] > s["four_errors"] for s in sentences),
        gains=sum(h["fifth"] > h["four"] for h in occurrences),
        losses=sum(h["fifth"] < h["four"] for h in occurrences),
        gains_also_edited=sum(h["fifth"] and not h["four"] and h["edited"] for h in occurrences),
        novel=sum(h["fifth"] and not h["any4"] for h in occurrences),
        edited_novel=sum(h["edited"] and not h["any4"] for h in occurrences),
    )
    print(
        key,
        model,
        "edit",
        out["edited_errors"],
        out["edited_hits"],
        "5-way",
        out["fifth_errors"],
        out["fifth_hits"],
        "changes",
        out["better"],
        out["worse"],
        "fallback",
        out["fallback"],
    )
    return out, sentences, occurrences, segments


def main(keys, paired=None, confirmation=None):
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate trial")
    items = cohort()
    summary, details, hits, segments = [], [], [], []
    for key in keys:
        for model in MODELS:
            if model == "llama" and paired is not None and key not in paired:
                continue
            out, sentences, occurrences, choices = evaluate(key, model, items, confirmation)
            summary.append(out)
            details.extend(sentences)
            hits.extend(occurrences)
            segments.extend(choices)
    OUTPUT.mkdir(exist_ok=True)
    dump("summary.csv", summary)
    dump("prompts.csv", [dict(prompt=k, chars=len(PROMPTS[k]), text=PROMPTS[k]) for k in keys])
    dump("sentences.csv", details)
    dump("positions.csv", hits)
    dump("decisions.csv", segments)
    dump(
        "errors.csv",
        [
            {
                k: v
                for k, v in row.items()
                if k in ("prompt", "model", "number", "dataset", "units", "reason", "finish", "han")
                or k.endswith("_errors")
            }
            for row in details
        ],
    )
    dump("hits.csv", [{k: v for k, v in row.items() if not k.endswith("_form")} for row in hits])
    return summary, details, hits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="*", default=list(PROMPTS))
    main(p.parse_args().keys)
