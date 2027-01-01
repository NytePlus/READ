# 实验目的：离线比对冻结的初稿、检索计划与交叉复选输出，并汇总两套全量结果。
# Search            | Draft hits | Five-way coverage | Final hits
# SearXNG           |      14/25 |             23/25 |      16/25
# DDGS              |      14/25 |             23/25 |      20/25
# DDGS archive plan |      16/25 |             25/25 |      23/25
"""Generate small publishable CSV tables from the private runs. No utterances or queries."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path

from audit_fifth_base import read
from audit_live24_eval import table
from model.backends.live_search import SEARCH_ID as DDGS
from model.backends.searxng_search import SEARCH_ID as SEARXNG


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def responses(root, engine):
    from audit_devfull_evidence import digest

    directory = root / "web" / engine
    values = {}
    for stage in ("base", "ed"):
        name = "repeat25-" + stage
        with (directory / (name + ".req")).open() as f:
            jobs = {digest(job): job for job in map(json.loads, f)}
        with gzip.open(directory / (name + ".ans.gz"), "rt") as f:
            for reply in map(json.loads, f):
                assert reply["provider"] == {"ddgs": DDGS, "searxng": SEARXNG}[engine]
                job = jobs.pop(reply["key"])
                for scope, q in job["calls"]:
                    item = reply["results"][scope]
                    assert values.setdefault((stage, scope, q), item) == item
        assert not jobs
    return values


def check_overlap(a, b, tag, *, same_backend):
    for stage in ("base", "ed"):
        ka = {k for k in a if k[0] == stage}
        kb = {k for k in b if k[0] == stage}
        both = ka & kb
        if not same_backend and stage == "base":
            assert ka == kb
        if same_backend:
            assert all(a[k] == b[k] for k in both)
        row = dict(comparison=tag, stage=stage, left=len(ka), right=len(kb), shared=len(both))
        for label, results in (("left", a), ("right", b)):
            local = [results[k] for k in both]
            row[label + "_ok"] = sum(r["status"] == "ok" for r in local)
            row[label + "_gutenberg"] = sum(
                any(h["site"] == "gutenberg.org" or h["site"].endswith(".gutenberg.org") for h in r["hits"])
                for r in local
            )
        yield row


def word_forms(runs, out):
    """Report stand-alone and possessive matches in the LM's evidence only. Never rescore ASR."""
    import re
    from audit_fifth_base import rows
    from model.probability.bayes05 import normalize

    live = Path(os.environ["FULL05"]).parent / "live24"
    datasets = ("LS-clean", "LS-other", "SPGI-val")
    ids = dict(enumerate(rows(runs["ddgs"] / "cache" / "plans.jsonl"), 1))
    assert len(ids) == 24
    positions = read_table(runs["ddgs"] / "report" / "positions.csv")
    reference = {
        u: s
        for ds in datasets
        for u, s in read(live / "rb05final" / "distinct4" / ds / "contexts.json").items()
    }
    contexts = {"archive": reference}
    for name, folder in runs.items():
        contexts[name] = rows(*(folder / "run" / "final" / ds / "contexts.jsonl" for ds in datasets))
    records = []
    for p in positions:
        n = int(p["number"])
        row = dict(number=n, position=p["position"], target=p["target"])
        target = normalize(p["target"]).lower()
        pattern = r"(?<![\w'])" + re.escape(target) + r"(?:'s)?(?![\w'])"
        for name, batch in contexts.items():
            data = batch[ids[n]]["text"].split("\n")[1].lower()
            row[name + "_standalone"] = int(" " + target + " " in " " + data + " ")
            row[name + "_including_possessives"] = int(bool(re.search(pattern, data)))
        records.append(row)
    assert len(records) == 25
    table(out / "ddgs25-evidence.csv", records)


def sample(root, out):
    sx = root / "repeat25"
    dd = root / "ddgs" / "repeat25"
    original = root / "oldplan" / "repeat25"
    for part in ("cache/plans.jsonl", "web/{}/repeat25-base.req"):
        assert (sx / part.format("searxng")).read_bytes() == (dd / part.format("ddgs")).read_bytes()
    for kind in ("direct", "input"):
        files = sorted((sx / kind).glob("*.jsonl"))
        assert len(files) == 3
        for f in files:
            assert f.read_bytes() == (dd / kind / f.name).read_bytes()
            if kind == "input":
                assert f.read_bytes() == (original / kind / f.name).read_bytes()
    word_forms(dict(searxng=sx, ddgs=dd, oldplan=original), out)
    a = responses(sx, "searxng")
    b = responses(dd, "ddgs")
    c = responses(original, "ddgs")
    paired = [
        *check_overlap(a, b, "searxng_vs_ddgs", same_backend=False),
        *check_overlap(b, c, "ddgs_vs_oldplan", same_backend=True),
    ]
    table(out / "ddgs25-queries.csv", paired)
    metrics = []
    for label, base in (("searxng", sx), ("ddgs", dd), ("oldplan", original)):
        res = read(base / "report" / "totals.json")
        for stage, r in res["metrics"].items():
            if stage == "prior_sweep":
                continue
            if stage == "dev" and label != "searxng":
                continue
            name = "archive" if stage == "dev" else label
            key = {"four": "original_coverage", "draft": "draft_coverage", "flash": "coverage"}.get(stage)
            metrics.append(dict(run=name, stage=stage, **r, coverage=res["coverage"][key] if key else ""))
    table(out / "ddgs25-stages.csv", metrics)
    keys = ["number", "position", "target"]
    compare = []
    get = lambda p: read_table(p / "report" / "positions.csv")
    for s, d, o, x in zip(
        get(sx), get(dd), get(original), read_table(dd / "report" / "cross.csv"), strict=True
    ):
        assert all(len({v[k] for v in (s, d, o, x)}) == 1 for k in keys)
        assert all(s[k] == d[k] for k in ("four", "draft", "draft_bayes"))
        assert d["bayes"] == x["new_new"] and s["bayes"] == x["sx_sx"]
        record = {k: d[k] for k in (*keys, "four", "draft", "original_coverage")}
        for tag, row in (("sx", s), ("ddgs", d), ("oldplan", o)):
            if tag == "oldplan":
                record["oldplan_draft"] = o["draft"]
            for key in ("flash", "coverage", "bayes", "bayes_hit"):
                record[tag + "_" + key] = row[key]
        record["archive"] = d["dev"]
        record["delta"] = int(d["bayes_hit"]) - int(s["bayes_hit"])
        compare.append(record)
    assert len(compare) == 25
    table(out / "ddgs25-compare.csv", compare)
    for label in ("positions", "cross", "cross-totals", "matched-queries"):
        table(out / ("devfull-" + label + ".csv"), read_table(sx / "report" / (label + ".csv")))
    for prefix, base in (("ddgs25", dd), ("oldplan25", original)):
        for label in (
            "positions",
            "cross",
            "cross-totals",
            "matched-queries",
            "search",
            "history",
            "history-totals",
        ):
            table(out / (prefix + "-" + label + ".csv"), read_table(base / "report" / (label + ".csv")))


def by_passage(root, out, ds):
    """Group frozen predictions without rerunning search or changing predictions."""
    from audit_fifth_base import rows

    reports = rows(out / (ds + ".jsonl"))
    prompts = rows(root / "prompts" / (ds + ".jsonl"))
    assert reports.keys() == prompts.keys()
    for flag in (False, True):
        group = [r for uid, r in reports.items() if bool(prompts[uid]["passage"]) == flag]
        if not group:
            continue
        units = sum(r["n"] for r in group)
        for method in group[0]["sd"]:
            s, d, i = [sum(r["sd"][method][k] for r in group) for k in range(3)]
            errors = sum(r["errors"][method] for r in group)
            assert errors == s + d + i
            yield dict(
                dataset=ds,
                has_passage=int(flag),
                method=method,
                utterances=len(group),
                units=units,
                errors=errors,
                S=s,
                D=d,
                I=i,
                rate=round(100 * errors / units, 6),
            )


def full(root, out):
    def counts(ds):
        record = read(out / (ds + "-summary.json"))
        stages = (
            "utterances history reused_draft draft_fail spell_fail source_fail sent_utterances "
            "hit_utterances logical restricted sent ok empty error verification_rejected "
            "attested number valid_edits retained_prior chapter segments selected_fifth raw_asr_differences"
        )
        return dict(
            dataset=ds,
            units=record["metrics"][0]["units"],
            **{k: record["counts"].get(k, 0) for k in stages.split()},
            **record["oracle_errors"],
        )

    datasets = ("LS-clean", "ASRU-test")
    for file, key in (("summary", "metrics"), ("paired", "paired")):
        table(
            out / ("devfull-" + key + ".csv"),
            [r for ds in datasets for r in read_table(out / (ds + "-" + file + ".csv"))],
        )
    table(out / "devfull-clean-positions.csv", read_table(out / "LS-clean-positions.csv"))
    table(out / "devfull-stages.csv", [counts(ds) for ds in datasets])
    table(out / "devfull-context.csv", [r for ds in datasets for r in by_passage(root, out, ds)])
    table(
        out / "devfull-search.csv",
        read_table(root / "repeat25/report/search.csv") + read_table(out / "search.csv"),
    )


if __name__ == "__main__":
    os.umask(0o077)
    assert __debug__ and "GUXIAOYU_AISPEECH_AIP_KEY" not in os.environ
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sample", "full"])
    root = Path(os.environ["DEVFULL"])
    dest = root / "report"
    dest.mkdir(exist_ok=True)
    {"sample": sample, "full": full}[parser.parse_args().stage](root, dest)
