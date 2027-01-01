# 实验目的：按用途和查询去重，区分终态、引擎单次失败、备用搜索与真实的公共书籍命中。
# SearXNG   | Unique queries | Nonempty | Terminal errors | Gutenberg
# Sample    |            152 |       86 |               0 |         0
# LS-clean  |          13859 |     9242 |               0 |       232
# ASRU-test |           5933 |     3169 |               0 |         0
"""Read only final per-query records. No request content is exported."""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

from audit_devfull_assemble import batches
from audit_devfull_evidence import WEB, digest, identifier, replies
from audit_devfull_plan import DX, SIZES
from model.backends.public_library import book_url


def collect(names):
    distinct = {}
    for name in names:
        records = replies(name)
        with (WEB / (name + ".req")).open() as src:
            for job in map(json.loads, src):
                row = records[digest(job)]
                for scope, query in job["calls"]:
                    response = row["results"][scope]
                    if distinct.setdefault((scope, query), response) != response:
                        raise ValueError("Unstable cached query")
    return distinct


def aggregate(dataset, distinct):
    engines = defaultdict(Counter)
    total = Counter()
    for item in distinct.values():
        attempts = item.get("attempts", [])
        assert bool(item["hits"]) == (item["status"] == "ok")
        if "attempts" in item:
            assert 1 <= len(attempts) <= 2
            assert (item["status"] == "ok") == any(a["status"] == "ok" for a in attempts)
        for i, attempt in enumerate(attempts):
            engine = engines[attempt["engine"]]
            engine.update(requests=1, fallback=int(i > 0))
            engine[attempt["status"]] += 1
        total.update(requests=1, fallback=len(attempts) > 1)
        total[item["status"]] += 1
        if attempts and item["status"] == "empty" and {a["status"] for a in attempts} != {"empty"}:
            total["partial"] += 1
        for tag, check in (
            ("book", lambda h: book_url(h.get("url", ""))),
            ("gutenberg", lambda h: h["site"] == "gutenberg.org" or h["site"].endswith(".gutenberg.org")),
        ):
            if any(map(check, item["hits"])):
                total[tag] += 1
                if attempts:
                    engines[attempts[-1]["engine"]][tag] += 1
    for name, c in [("all", total), *sorted(engines.items())]:
        failures = sum(c[k] for k in ("error", "upstream_error", "transport_error", "malformed"))
        assert c["requests"] == c["ok"] + c["empty"] + failures
        yield dict(
            dataset=dataset,
            engine=name,
            requests=c["requests"],
            nonempty=c["ok"],
            empty=c["empty"],
            failures=failures,
            fallback=c["fallback"] if engines else "",
            partial_empty=c["partial"] if engines and name == "all" else "",
            gutenberg=c["gutenberg"],
            canonical_book=c["book"],
        )


if __name__ == "__main__":
    os.umask(0o077)
    assert __debug__ and "GUXIAOYU_AISPEECH_AIP_KEY" not in os.environ
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat25", action="store_true")
    if parser.parse_args().repeat25:
        runs = {"Dev repeat": ["repeat25-base", "repeat25-ed"]}
    else:
        runs = {
            ds: [identifier(ds, lo, hi, k) for lo, hi, _ in batches(ds) for k in ("base", "ed")]
            for ds in SIZES
        }
    report = []
    for ds, names in runs.items():
        distinct = collect(names)
        report.extend(dict(stage="all", **r) for r in aggregate(ds, distinct))
        for label in ("base", "ed"):
            subset = {
                key: v for key, v in distinct.items() if (key[0] in {"edition", "term"}) == (label == "ed")
            }
            report.append(dict(stage=label, **next(aggregate(ds, subset))))
    for r in report:
        if r["engine"] == "all":
            print(r)
    with (DX / "report" / "search.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
