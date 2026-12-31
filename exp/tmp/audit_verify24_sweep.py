# 实验目的：锁定五路候选和 REFLECT 原始代价，检查同一拼写加分在全部目标位置的作用。
# Positions | Reference words | Weights
#        25 |             643 | 0,1,2,4,8,12,16,24,32
"""The same lexical feature applies to every matching path. Save decisions before evaluation."""

import csv
import sys
from pathlib import Path

from audit_fifth_base import costs, join, rows, line
from audit_short24 import ROOT, SIZES, cohort

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from lexical import choose_segment, changed_spellings

WEIGHTS = (0, 1, 2, 4, 8, 12, 16, 24, 32)


def predict(root):
    scores = rows(*(root / "score" / (ds + ".jsonl") for ds in SIZES))
    assert len(scores) == 24
    records = []
    for item in cohort():
        q = item["q"]
        u = q["id"]
        rec = scores[u]
        forms = changed_spellings(q["current"], rec["edited"])
        seq = rec["fifth"] or rec["placebo"]
        variants = {}
        for beta in WEIGHTS:
            picked = []
            for s in seq:
                a, t, losses = s["reads"], s["texts"], s["losses"]
                base = costs(t, a, losses, "en")
                k = choose_segment(t, a, base, forms, beta)
                picked.append((k, t[k]))
            variants[str(beta)] = dict(text=join(x[1] for x in picked), path=[x[0] for x in picked])
        records.append(dict(id=u, edits=forms, runs=variants))
    dest = root / "predictions.jsonl"
    dest.write_text("".join(line(x) for x in records))
    return dest


def evaluate(path):
    from audit_verify24_eval import references, assess

    preds = rows(path)
    summary = []
    locations = []
    for beta in WEIGHTS:
        hits = errors = 0
        missed = []
        for sent, ref, pos in references():
            p = preds[sent["id"]]
            text = p["runs"][str(beta)]["text"]
            er, result = assess(text, ref, pos)
            errors += er
            for (_, target), (ok, form) in zip(pos, result, strict=True):
                hits += ok
                if not ok:
                    missed.append(sent["number"])
                locations.append([sent["number"], " ".join(target), beta, form, ok])
        summary.append([beta, hits, errors, round(errors / 643 * 100, 3), " ".join(missed)])
    print(path.parent.name, [(b, h, e) for b, h, e, _, _ in summary], summary[6][-1])
    for name, cols, values in [
        ("sweep", "weight hits errors wer missed", summary),
        ("sweep_positions", "number target weight selected hit", locations),
    ]:
        with (path.parent / (name + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols.split())
            writer.writerows(values)


if __name__ == "__main__":
    files = [predict(ROOT / k) for k in sys.argv[1:]]
    for path in files:
        evaluate(path)
