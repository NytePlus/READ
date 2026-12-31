# 实验目的：冻结复选输出后，独立统计 25 个目标位置的覆盖、REFLECT 选择、整句错误和最小分差。
# Sentences | Positions | Reference units
#        24 |        25 |             643
"""Offline evaluation only. Neither the generator nor the scorer imports this file."""

import csv
import sys
from collections import Counter

import editdistance
from audit_fifth_base import costs, join, pick, rows, wer
from audit_fifth_report import occurrence, seg_oracle
from audit_short24 import ROOT, SIZES, cohort


def records(name):
    with (ROOT.parent / "context24-recall/report" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["prompt"] == "g11"]


def references():
    items = cohort()
    sents = records("sentences")
    targets = records("positions")
    assert len(sents) == 24 and len(targets) == 25
    for i, (item, sent) in enumerate(zip(items, sents, strict=True), 1):
        assert item["q"]["current"] == sent["current"] and item["q"]["id"] == sent["id"]
        assert i == int(sent["number"])
        ref = wer(sent["reference"], "en")
        pos = [(int(r["pos"]), tuple(r["target"].split())) for r in targets if int(r["number"]) == i]
        assert pos and all(tuple(ref[j : j + len(w)]) == w for j, w in pos)
        yield sent, ref, pos


def assess(text, ref, pos):
    units = wer(text, "en")
    stats = [occurrence(ref, j, w, units) for j, w in pos]
    return editdistance.eval(ref, units), stats


def diagnostic(segs, ref, pos):
    scores = [costs(s["texts"], s["reads"], s["losses"], "en") for s in segs]
    chosen = [pick(s, s["losses"], "en") for s in segs]
    spans = [s["texts"][k] for s, k in zip(segs, chosen)]
    best = {}
    for m, (s, winner, values) in enumerate(zip(segs, chosen, scores)):
        for k, alt in enumerate(s["texts"]):
            trial = join(spans[:m] + [alt] + spans[m + 1 :])
            for n, (ok, _) in enumerate(assess(trial, ref, pos)[1]):
                if ok:
                    delta = values[k] - values[winner]
                    row = (round(delta, 4), m, k, winner)
                    best[n] = min(row, best.get(n, row))
    return join(spans), best


def report(key):
    score = rows(*(ROOT / key / "score" / (ds + ".jsonl") for ds in SIZES))
    assert len(score) == 24
    summary = Counter()
    details = []
    for s, ref, pos in references():
        d = score[s["id"]]
        five = d["fifth"] or d["placebo"]
        base = d["four"]
        summary["units"] += len(ref)
        summary["min4"] += seg_oracle(ref, base, "en")
        summary["min5"] += seg_oracle(ref, five, "en")
        a = [join(g["texts"][k] for g in base) for k in range(4)]
        orig, _ = diagnostic(base, ref, pos)
        final, best = diagnostic(five, ref, pos)
        vals = {"four": orig, "edited": d["edited"], "fifth": final}
        before = [assess(h, ref, pos)[1] for h in a]
        metrics = {}
        for name, h in vals.items():
            errors, metrics[name] = assess(h, ref, pos)
            summary[name + "_errors"] += errors
        for n, (j, w) in enumerate(pos):
            any4 = max(x[n][0] for x in before)
            any5 = max(any4, metrics["edited"][n][0])
            summary["any4"] += any4
            summary["any5"] += any5
            detail = dict(number=int(s["number"]), target=" ".join(w), any4=any4, any5=any5)
            for name, stats in metrics.items():
                hit, form = stats[n]
                summary[name] += hit
                detail[name] = form
                detail[name + "_hit"] = hit
            detail["gap"] = best.get(n, ("",))[0]
            details.append(detail)
    assert len(details) == 25 and summary["units"] == 643
    print(key, dict(summary))
    print("Missing", [(d["number"], d["edited"]) for d in details if not d["any5"]])
    print("Missed", [(d["number"], d["gap"]) for d in details if d["any5"] and not d["fifth_hit"]])
    with (ROOT / key / "positions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    return summary, details


if __name__ == "__main__":
    for key in sys.argv[1:]:
        report(key)
