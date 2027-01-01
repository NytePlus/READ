# 实验目的：复核同一组冻结预测的覆盖率、来源、胜出分段和不同权重下的错误，并导出逐句明细。
# Sentences | Terms | Targets | Four | Fifth | REFLECT | REFLECT +16
#        24 |    13 |      25 | 5/25 | 25/25 |    9/25 |       25/25
"""Evaluation only. No calls, input selection or inference in this process."""

import csv
import json
from collections import Counter

from audit_fifth_base import SYSTEMS, costs, join, rows, wer
from audit_verify24_eval import references, assess
from audit_verify24_sweep import ROOT, SIZES, WEIGHTS, changed_spellings
from audit_verify24_legacy import adjusted_costs

KEYS = "direct verify ground source rank focus spell word".split()
NAMES = [*SYSTEMS, "Flash"]
B = "16"


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def dump(name, data):
    with (ROOT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        for row in data:
            w.writerow(
                {
                    k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
                    for k, v in row.items()
                }
            )


def write():
    info = table(ROOT / "trace.csv")
    records = rows(*(ROOT / "word" / "score" / (ds + ".jsonl") for ds in SIZES))
    pred = rows(ROOT / "word/predictions.jsonl")
    inputs = []
    positions = []
    sentences = []
    segs = []
    changed = Counter()
    selected = Counter()
    anchors = {}
    direct = rows(*(ROOT / "direct" / "score" / (ds + ".jsonl") for ds in SIZES))
    for (s, ref, targets), item in zip(references(), info, strict=True):
        u = s["id"]
        assert u == item["id"]
        row = records[u]
        anchors[u] = row["four"], row["placebo"]
        out = pred[u]
        seq = row["fifth"] or row["placebo"]
        orig = s["current"]
        edits = changed_spellings(orig, row["edited"])
        assert list(edits) == out["edits"]
        paths = [join(seg["texts"][k] for seg in row["four"]) for k in range(4)]
        final = out["runs"][B]
        raw = out["runs"]["0"]
        inputs.append(
            dict(
                id=u,
                original=orig,
                edited=row["edited"],
                segments=[
                    {
                        "texts": g["texts"],
                        "reads": g["reads"],
                        "costs": costs(g["texts"], g["reads"], g["losses"], "en"),
                    }
                    for g in seq
                ],
            )
        )

        chosen = final["path"]
        assert join(seg["texts"][k] for seg, k in zip(seq, chosen, strict=True)) == final["text"]
        assert wer(join(seg["texts"][-1] for seg in seq), "en") == wer(row["edited"], "en")
        selected.update(NAMES[k] for k in chosen)
        for m, seg in enumerate(seq):
            t, a, losses = seg["texts"], seg["reads"], seg["losses"]
            base = costs(t, a, losses, "en")
            adj = adjusted_costs(t, base, edits, 16)
            before, after = raw["path"][m], chosen[m]
            for j, values in ((before, base), (after, adj)):
                assert j == min(range(5), key=lambda k: (values[k], a[k], t[k]))
            if before != after:
                changed[NAMES[after]] += 1
            for k in range(5):
                segs.append(
                    dict(
                        number=s["number"],
                        id=u,
                        segment=m,
                        start=seg["start"],
                        end=seg["end"],
                        system=NAMES[k],
                        text=t[k],
                        acoustic=a[k],
                        nll=losses[k],
                        original_cost=base[k],
                        credit=base[k] - adj[k],
                        adjusted_cost=adj[k],
                        original_winner=int(k == before),
                        winner=int(k == after),
                    )
                )
        texts = dict(
            four=orig,
            direct=direct[u]["edited"],
            extra=row["edited"],
            unmodified=raw["text"],
            adjusted=final["text"],
        )
        results = {k: assess(t, ref, targets) for k, t in texts.items()}
        sentences.append(
            dict(
                **item,
                **texts,
                reference=s["reference"],
                **{k + "_errors": v[0] for k, v in results.items()},
                units=len(ref),
            )
        )
        for z, (j, w) in enumerate(targets):
            before = [assess(t, ref, targets)[1][z] for t in paths]
            position = dict(
                number=s["number"],
                id=u,
                target=" ".join(w),
                index=j,
                any4=max(ok for ok, _ in before),
                any5=max([ok for ok, _ in before] + [results["extra"][1][z][0]]),
                **{n: b[1] for n, b in zip(SYSTEMS, before, strict=True)},
            )
            for k, v in results.items():
                ok, form = v[1][z]
                position[k] = form
                position[k + "_hit"] = ok
            positions.append(position)
    (ROOT / "scorer_input.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in inputs)
    )
    for a, d in zip(positions, table(ROOT / "word/positions.csv"), strict=True):
        assert a["target"] == d["target"] and a["number"] == d["number"]
        assert int(d["any4"]) == a["any4"] and int(d["four_hit"]) == a["four_hit"]
        a["min_original_gap"] = d["gap"]
    print("winners", selected, "flips", changed)
    print(
        "positions",
        {
            k: sum(d[k] for d in positions)
            for k in positions[0]
            if k.endswith("_hit") or k in ("any4", "any5")
        },
    )
    print("errors", {k: sum(d[k] for d in sentences) for k in sentences[0] if k.endswith("_errors")})
    summary = []
    grid = []
    for key in KEYS:
        scores = rows(*(ROOT / key / "score" / (ds + ".jsonl") for ds in SIZES))
        assert all(anchors[u] == (r["four"], r["placebo"]) for u, r in scores.items())
        p = table(ROOT / key / "positions.csv")
        sweep = table(ROOT / key / "sweep.csv")
        assert int(sweep[0]["hits"]) == sum(int(x["fifth_hit"]) for x in p)
        correct = {name: sum(int(x[name]) for x in p) for name in ("any4", "any5", "edited_hit", "fifth_hit")}
        error = sum(assess(scores[s["id"]]["edited"], ref, targets)[0] for s, ref, targets in references())
        summary.append(
            dict(
                method=key,
                **correct,
                final_hit=sweep[6]["hits"],
                edited_errors=error,
                fifth_errors=sweep[0]["errors"],
                final_errors=sweep[6]["errors"],
            )
        )
        grid.extend(dict(method=key, **x) for x in sweep)
    holdout = table(ROOT / "word/sweep_positions.csv")
    cv = []
    for name in sorted({d["target"] for d in positions}):
        training = Counter()
        for r in holdout:
            if r["target"] != name:
                training[int(r["weight"])] += int(r["hit"])
        b = min(WEIGHTS, key=lambda k: (-training[k], k))
        tests = [int(r["hit"]) for r in holdout if r["target"] == name and int(r["weight"]) == b]
        cv.append(dict(target=name, weight=b, count=len(tests), hits=sum(tests)))
    print("held-out weight only", sum(r["hits"] for r in cv), [d for d in cv if d["hits"] != d["count"]])
    for name, data in [
        ("systems", summary),
        ("grid", grid),
        ("positions", positions),
        ("sentences", sentences),
        ("decisions", segs),
        ("weight-holdout", cv),
    ]:
        dump("web24-" + name + ".csv", data)


if __name__ == "__main__":
    write()
