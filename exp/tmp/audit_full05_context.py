# 实验目的：用同一句已缓存的历史、检索和复选结果核实 160 上限删掉了哪类内容以及各类净词错变化。
# Errors, 160 minus full | LS-clean | LS-other | ASRU-test | TALCS-test
# All rows               |      +47 |      +45 |       +48 |       +660
# Only history shortened |      +30 |      +34 |         0 |       +621
"""Classify by input lengths only, before joining error counts. Descriptive, not a new policy."""

import json
import sys
from collections import Counter, defaultdict

from audit_full05_report import REPORT, ROOT, SIZES, SOURCE_PAIRS, by_dataset, save

LABELS = ("unchanged", "history_part", "history_all", "retrieval_only")


def category(h, r):
    if h + r <= 160:
        return "unchanged"
    if not h:
        return "retrieval_only"
    if r >= 160:
        return "history_all"
    return "history_part"


def attribution(ds, records):
    # Reuse the full set without selecting by the outcome or the presence of hits.
    from audit_full05_eval import paired

    if ds == "ASRU-test":
        for r in records:
            e = r["errors"]
            assert e["history"] == e["none"] and e["full"] == e["retrieval"]
    metrics = {r["method"]: r for r in by_dataset("metrics", ds)}
    stats = paired(ds, records, SOURCE_PAIRS)
    for row in stats:
        for k in ("method", "control"):
            m = metrics[row[k]]
            row[k + "_errors"] = m["errors"]
            row[k + "_rate"] = m["rate"]
        assert row["method_errors"] - row["control_errors"] == row["difference"]
    save(ds + "-sources", stats)
    print("sources", ds, [r["difference"] for r in stats])


def describe(ds):
    with (REPORT / (ds + ".jsonl")).open() as f:
        base = {r["id"]: r for r in map(json.loads, f)}
    assert len(base) == SIZES[ds]
    attribution(ds, list(base.values()))
    bucket = defaultdict(Counter)
    total = Counter()
    for path in sorted((ROOT / "run").glob(ds + ".*-of-*.jsonl")):
        with path.open() as f:
            for sc in map(json.loads, f):
                o = sc["outputs"]
                h, r = (o[k]["units"] for k in ("history", "retrieval"))
                assert o["full"]["units"] == h + r and o["160"]["units"] == min(160, h + r)
                label = category(h, r)
                kh = min(h, max(0, 160 - r))
                if label == "unchanged":
                    assert o["160"] == o["full"]
                item = base.pop(sc["id"])
                e = item["errors"]
                a = dict(
                    rows=1,
                    units=item["n"],
                    history=h,
                    kept_history=kh,
                    retrieved=r,
                    kept_retrieved=min(160, r),
                    full=e["full"],
                    trimmed=e["160"],
                    history_first=e["history_last"],
                    delta=e["160"] - e["full"],
                    improved=int(e["160"] < e["full"]),
                    worse=int(e["160"] > e["full"]),
                )
                bucket[label].update(a)
                total.update(a)
    assert not base
    [expected] = [r for r in by_dataset("deltas", ds) if r["control"] == "full"]
    assert total["delta"] == expected["difference"] and total["rows"] == SIZES[ds]
    for key in ("improved", "worse", "units"):
        assert total[key] == expected[key]
    result = []
    for key, stats in [(k, bucket[k]) for k in LABELS if k in bucket] + [("total", total)]:
        print(ds, key, stats["rows"], stats["delta"], stats["improved"], stats["worse"])
        result.append(dict(dataset=ds, group=key, **stats))
    save(ds + "-context", result)


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        if ds not in SIZES:
            raise ValueError(ds)
        describe(ds)
