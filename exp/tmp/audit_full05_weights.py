# 实验目的：固定五路和 160 前文，离线重放开发阶段已有的全部权重，诊断漏词对语言分系数的敏感性。
# Fixed cap, % | LS-clean | LS-other | ASRU-test | TALCS-test | matched hits
# λ = 2.50     |    1.658 |    3.321 |     8.806 |     23.556 |        10/23
# λ = 0.63     |    1.616 |    3.201 |     6.799 |      9.097 |         7/23
"""Post-hoc accounting only. Leave production outputs untouched and keep every previously tested weight."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import editdistance
from audit_fifth_base import corpus_dir, join, language, rows, wer
from audit_fifth_report import occurrence, trace
from audit_full05_controls import acoustic
from audit_full05_report import DEV, ROOT, SIZES, save

from model.probability.bayes05 import WEIGHT

GRID = Path(__file__).resolve().parents[1] / "table2_fifth/bayes05-sensitivity.csv"


def analyze(ds):
    with GRID.open(encoding="utf-8-sig", newline="") as f:
        dev = {float(r["weight"]): int(r["minimum"]) for r in csv.DictReader(f)}
    assert len(dev) == 29 and WEIGHT == 2.5 and {0, 0.63, 2.25, WEIGHT} <= dev.keys()
    rollup = {weight: Counter() for weight in dev}
    selected = rows(ROOT / "production" / ds / "decisions.jsonl")
    gold = rows(corpus_dir(ds) / (ds + ".jsonl"))
    anchors = {r["id"]: r["markers"] for r in json.loads((DEV / "distinct4.json").read_bytes())}
    lang = language(ds)
    assert gold.keys() == selected.keys() and len(gold) == SIZES[ds]
    n = target_count = 0
    for row in acoustic(ds):
        u = row["id"]
        data = row["fifth"] or row["placebo"]
        actual = selected.pop(u)
        assert actual["weight"] == WEIGHT
        # Freeze all 29 paths using saved NLLs and READ. Only then inspect that row's reference.
        predictions = {}
        for weight in dev:
            parts = []
            for seg, decision in zip(data, actual["segments"], strict=True):
                r, losses, texts = decision["reads"], decision["losses"], seg["texts"]
                assert r == seg["reads"] and len(texts) == len(losses) == len(r) == 5
                j = min(range(5), key=lambda i: (r[i] + weight * losses[i], r[i], texts[i]))
                if weight == WEIGHT:
                    assert decision["index"] == j
                parts.append(texts[j])
            predictions[weight] = join(parts)
        assert actual["texts"] == [predictions[WEIGHT]]
        ref = wer(gold[u]["text"], lang)
        n += len(ref)
        target_count += len(anchors.get(u, []))
        memo = {}
        for weight, text in predictions.items():
            hyp = wer(text, lang)
            if hyp not in memo:
                s, d, i = trace(ref, hyp)[0]
                assert s + d + i == editdistance.eval(ref, hyp) and len(hyp) == len(ref) + i - d
                hits = sum(
                    occurrence(ref, m["position"], tuple(m["target"].split()), hyp)[0]
                    for m in anchors.get(u, [])
                )
                memo[hyp] = dict(
                    errors=s + d + i, sub=s, delete=d, insert=i, exact=int(s + d + i == 0), hits=hits
                )
            rollup[weight].update(memo[hyp])
    assert not selected
    result = []
    for weight, values in rollup.items():
        hits = values.pop("hits")
        result.append(
            dict(
                dataset=ds,
                metric="WER" if ds.startswith("LS-") else "MER",
                weight=str(weight),
                n=SIZES[ds],
                units=n,
                rate=round(100 * values["errors"] / n, 5),
                **values,
                target_count=target_count,
                hits=hits if target_count else "",
                dev_minimum=dev[weight],
            )
        )
        if weight in (0, 0.63, 2.25, WEIGHT):
            print(ds, weight, values["errors"], result[-1]["rate"], values["delete"], hits)
    save(ds + "-weights", result)


def check_cuts(ds):
    """Repeat crop and source contrasts at the pre-existing Table 2 coefficient, without its length term."""
    from audit_fifth_base import PARAMS
    from audit_full05_eval import paired
    from audit_full05_report import REPORT, SOURCE_PAIRS, by_dataset
    from model.probability.bayes05 import decode

    weight = PARAMS[0]
    assert weight == 0.63
    lang = language(ds)
    gold = rows(corpus_dir(ds) / (ds + ".jsonl"))
    saved = rows(*sorted((ROOT / "run").glob(ds + ".*-of-*.jsonl")))
    half = rows(ROOT / "half" / ds / "decisions.jsonl")
    primary = rows(REPORT / (ds + ".jsonl"))
    assert saved.keys() == half.keys() == primary.keys() == gold.keys()
    summary = []
    totals = Counter()
    for row in acoustic(ds):
        u = row["id"]
        data = row["fifth"] or row["placebo"]
        base = primary.pop(u)
        cache = saved.pop(u)
        assert cache["row_hash"] == row["row_hash"]
        k = cache["outputs"]
        losses = {
            **{key: k[key]["losses"] for key in ("full", "160", "history", "retrieval", "none")},
            "half": [q["losses"] for q in half.pop(u)["segments"]],
        }
        frozen = {name: decode(data, costs, weight)[0] for name, costs in losses.items()}
        ref = wer(gold[u]["text"], lang)
        errors = {name: editdistance.eval(ref, wer(text, lang)) for name, text in frozen.items()}
        assert len(ref) == base["n"]
        errors["primary"] = base["errors"]["160"]
        totals.update(errors)
        summary.append(dict(group=base["group"], n=base["n"], errors=errors))
    assert not primary and not saved and not half
    [anchor] = [r for r in by_dataset("weights", ds) if float(r["weight"]) == weight]
    assert totals["160"] == anchor["errors"]
    contrasts = paired(ds, summary, [("160", "full"), ("half", "full"), ("160", "primary"), *SOURCE_PAIRS])
    for r in contrasts:
        for k in ("method", "control"):
            r[k + "_weight"] = WEIGHT if r[k] == "primary" else weight
            r[k + "_errors"] = totals[r[k]]
            r[k + "_rate"] = round(100 * totals[r[k]] / r["units"], 5)
    save(ds + "-cuts063", contrasts)
    print("cuts", ds, dict(totals))


if __name__ == "__main__":
    cuts = sys.argv[1:2] == ["--cuts"]
    for ds in sys.argv[2 if cuts else 1 :]:
        if ds not in SIZES:
            raise ValueError(ds)
        if cuts:
            check_cuts(ds)
        else:
            analyze(ds)
