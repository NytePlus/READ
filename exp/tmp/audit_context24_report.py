# 实验目的：只根据已保存的 DeepSeek 纠错稿选取一套历史使用方式，冻结后再比较 Llama。
# prev20 on 24 sentences | Edited hits | Edited errors | Five hits | Five errors
# DeepSeek Flash         |       14/25 |            23 |      8/25 |          28
# Llama 3 8B Instruct    |        6/25 |            53 |      7/25 |          29
"""Offline-only development selection. This module never generates a completion."""

import argparse
import hashlib
import json
import os

import editdistance
from audit_context24 import WINDOWS, load_history
from audit_fifth_base import PARAMS, SYSTEMS, corpus_dir, costs, language, pick, rows, wer
from audit_fifth_parse import parse
from audit_fifth_report import TARGETS, occurrence
from audit_fifth_targets import wanted
from audit_short24 import FILE, ROOT, SIZES, checked, cohort, configure, gen, queries_for
from audit_short24_report import dump, evaluate, main as report

# These pairs were run in the initial comparison before DeepSeek-only tuning.
PILOT = ("none", "prev5", "prev20", "full", "related")
LOCK = ROOT / "selection.json"


def select():
    items = cohort()
    # Check all outputs and request hashes before bringing in any scoring data.
    runs = {}
    for key in WINDOWS:
        path = configure("deepseek", key) / FILE
        queries = queries_for(items, key)
        raw = checked(path, queries)
        assert len(raw) == 24
        runs[key] = (queries, raw, hashlib.sha256(path.read_bytes()).hexdigest())
    refs = {}
    for ds in SIZES:
        ids = {r["q"]["id"] for r in items if r["ds"] == ds}
        refs.update(wanted([corpus_dir(ds) / (ds + ".jsonl")], ids))
    trials = []
    for key, (queries, raw, digest) in runs.items():
        hits = positions = words = errors = fallback = history_chars = 0
        for item, q in zip(items, queries, strict=True):
            lang = language(item["ds"])
            uid = q["id"]
            text, status = parse(q["current"], raw[uid][0], lang)
            ref = wer(refs[uid]["text"], lang)
            hyp = wer(text, lang)
            words += len(ref)
            errors += editdistance.eval(ref, hyp)
            fallback += status not in ("edit", "same")
            history_chars += len(q["history"])
            for target in TARGETS:
                tokens = tuple(target.split())
                for i in range(len(ref)):
                    if ref[i : i + len(tokens)] == tokens:
                        positions += 1
                        hits += occurrence(ref, i, tokens, hyp)[0]
        assert (positions, words) == (25, 643)
        trials.append(
            dict(
                window=key,
                hits=hits,
                errors=errors,
                fallback=fallback,
                history_chars=history_chars,
                sha256=digest,
            )
        )
    trials.sort(key=lambda t: (-t["hits"], t["errors"], t["fallback"], t["history_chars"], t["window"]))
    return dict(winner=trials[0]["window"], trials=trials)


def contains(text, lang, target):
    tokens = wer(text, lang)
    return any(tokens[i : i + len(target)] == target for i in range(len(tokens)))


def repair_scores(winner, hits, sentences):
    """After selection, attribute each repair to its unique fifth-stream segment."""
    path = ROOT / f"deepseek-{winner}" / "score"
    scores = rows(*(path / (ds + ".jsonl") for ds in SIZES))
    for h in hits:
        if h["prompt"] != winner or h["model"] != "deepseek" or h["four"] or not h["edited"]:
            continue
        d = sentences[winner, "deepseek", h["number"]]
        lang = language(d["dataset"])
        target = tuple(h["target"].split())
        score = scores[d["id"]]
        parts = score["fifth"] or score["placebo"]
        found = [i for i, seg in enumerate(parts) if contains(seg["texts"][4], lang, target)]
        if len(found) != 1:
            raise ValueError(f"Check target alignment for sentence {h['number']}")
        seg = parts[found[0]]
        texts, acoustic, losses = seg["texts"], seg["reads"], seg["losses"]
        values = costs(texts, acoustic, losses, lang)
        best = pick(seg, losses, lang)
        order = sorted(range(5), key=lambda i: (values[i], acoustic[i], texts[i]))
        assert order[0] == best and contains(texts[best], lang, target) == bool(h["fifth"])
        diff = values[4] - values[best]
        audio = acoustic[4] - acoustic[best]
        lm = PARAMS[0] * (losses[4] - losses[best])
        yield dict(
            number=h["number"],
            target=h["target"],
            any4=h["any4"],
            kept=h["fifth"],
            segment=found[0],
            winner=(*SYSTEMS, "edited")[best],
            rank=order.index(4) + 1,
            acoustic_delta=round(audio, 6),
            weighted_lm_delta=round(lm, 6),
            length_and_guard_delta=round(diff - audio - lm, 6),
            total_delta=round(diff, 6),
        )


def paired(lock):
    keys = set(PILOT) | {lock["winner"]}
    # Include only original pairs and the locked winner. The rest are DeepSeek-only.
    winner = lock["winner"]
    confirm = ROOT.parent / "context24-confirm"
    summary, details, hits = report(WINDOWS, paired=keys, confirmation=(winner, confirm))
    # A fresh, single Llama run is always primary, regardless of whether a pilot existed.
    if winner in PILOT:
        _, pilot, _, _ = evaluate(winner, "llama", cohort())
        final = [r for r in details if r["model"] == "llama" and r["prompt"] == winner]
        changes = []
        for a, b in zip(pilot, final, strict=True):
            assert a["id"] == b["id"] and a["original"] == b["original"]
            changes.append(
                dict(
                    number=a["number"],
                    same_reply=int(a["generated"] == b["generated"]),
                    same_candidate=int(a["edited"] == b["edited"]),
                    same_fifth=int(a["fifth"] == b["fifth"]),
                    pilot_errors=a["edited_errors"],
                    confirmed_errors=b["edited_errors"],
                )
            )
        dump("confirmation.csv", changes)
    for trial in lock["trials"]:
        ds = next(x for x in summary if x["model"] == "deepseek" and x["prompt"] == trial["window"])
        assert (ds["edited_hits"], ds["edited_errors"], ds["fallback"]) == (
            trial["hits"],
            trial["errors"],
            trial["fallback"],
        )
    items = cohort()
    context = []
    for key in WINDOWS:
        groups = load_history(ROOT, items, key)
        for i, item in enumerate(items, 1):
            ids, text = groups[item["q"]["id"]]
            context.append(
                dict(
                    prompt=key,
                    number=i,
                    lines=len(ids),
                    characters=len(text),
                    ids=" ".join(ids),
                    history=text,
                )
            )
    by_number = {(r["prompt"], r["number"]): r for r in context}
    sentences = {(d["prompt"], d["model"], d["number"]): d for d in details}
    for r in hits:
        d = sentences[r["prompt"], r["model"], r["number"]]
        lang = language(d["dataset"])
        target = tuple(r["target"].split())

        history = by_number[r["prompt"], r["number"]]["history"]
        r["in_history"] = int(contains(history, lang, target))
        r["in_reply"] = int(contains(d["generated"], lang, target))
    dump("history.csv", context)
    dump("mentions.csv", [{k: v for k, v in r.items() if not k.endswith("_form")} for r in hits])
    for s in summary:
        group = [r for r in hits if r["prompt"] == s["prompt"] and r["model"] == s["model"]]
        s.update(
            in_history=sum(r["in_history"] for r in group),
            in_reply=sum(r["in_reply"] for r in group),
            four_misses=sum(not r["four"] for r in group),
            reply_on_misses=sum(r["in_reply"] and not r["four"] for r in group),
            repaired=sum(r["edited"] > r["four"] for r in group),
            damaged=sum(r["edited"] < r["four"] for r in group),
        )
    dump("summary.csv", summary)
    dump("selection.csv", lock["trials"])
    dump("repairs.csv", list(repair_scores(winner, hits, sentences)))


if __name__ == "__main__":
    os.umask(0o077)
    if not __debug__ or gen.FORMAT != "D" or "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ:
        raise SystemExit("Use an offline context evaluation session with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("select", "report"))
    args = p.parse_args()
    lock = select()
    if LOCK.exists():
        assert json.loads(LOCK.read_text()) == lock
    elif args.step == "select":
        with LOCK.open("x") as f:
            json.dump(lock, f, indent=2)
    else:
        raise ValueError("First freeze the DeepSeek-only selection")
    print("selected", lock["winner"])
    if args.step == "report":
        paired(lock)
    else:
        for r in lock["trials"]:
            print(r["window"], r["hits"], r["errors"], r["fallback"], r["history_chars"])
