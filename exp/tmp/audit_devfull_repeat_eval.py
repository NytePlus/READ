# 实验目的：在 24 句输出全部冻结后，对齐 25 个目标位置，分离初稿、检索候选和检索 LM 的影响。
# Plan and engine      | Four | Draft | Flash with tools | Pure Bayes | Bayes errors
# Fresh + SearXNG      |    5 |    14 |               19 |         16 |       25/643
# Same plan + DDGS     |    5 |    14 |               21 |         20 |       19/643
# Archive plan + DDGS  |    5 |    16 |               25 |         23 |       16/643
"""No prompts or search decisions are made here. Evaluation labels are used only offline."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from audit_devfull_plan import DX
from audit_fifth_base import read, rows, join, wer
from audit_live24_eval import LIVE, SYSTEM, references, assess, table
from audit_short24 import SIZES
from model.probability.bayes05 import decode

OUT = DX / "report"
FULL = Path(os.environ["FULL05"])


def selected(row, result):
    seq = row["fifth"] or row["placebo"]
    pred, details = decode(seq, [s["losses"] for s in result["segments"]])
    if result["texts"] != [pred] or result["segments"] != details or result["weight"] != 2.5:
        raise ValueError("Unexpected segment decision")
    assert result["context_units"] <= 160
    return pred


def evaluate():
    # Freeze all predictions before reading any references.
    systems = {}
    for ds, n in SIZES.items():
        direct, web = [rows(DX / x / (ds + ".jsonl")) for x in ("direct", "final")]
        a, b = [rows(DX / "acoustic" / x / "score" / (ds + ".jsonl")) for x in ("direct", "final")]
        p, q = [rows(DX / "run" / x / ds / "result.jsonl") for x in ("direct", "final")]
        history = rows(DX / "run" / "final" / ds / "history_only.jsonl")
        contexts = rows(DX / "run" / "final" / ds / "contexts.jsonl")
        raw = rows(DX / "input" / (ds + ".jsonl"))
        for batch in (direct, web, a, b, p, q, history, contexts, raw):
            assert len(batch) == n and batch.keys() == raw.keys()
        for uid in raw:
            assert a[uid]["four"] == b[uid]["four"]
            assert a[uid]["edited"] == direct[uid]["texts"][0]
            assert b[uid]["edited"] == web[uid]["texts"][0]
            assert hashlib.sha256(contexts[uid]["text"].encode()).hexdigest() == q[uid]["context_sha256"]
            systems[uid] = dict(
                four=raw[uid]["hyp"],
                draft=direct[uid]["texts"][0],
                draft_bayes=selected(a[uid], p[uid]),
                flash=web[uid]["texts"][0],
                history_only=selected(b[uid], history[uid]),
                bayes=selected(b[uid], q[uid]),
            )
    assert len(systems) == 24
    old = read(LIVE / "bayes05" / "distinct4.json")
    earlier = {}
    for ds in ("LS-clean", "LS-other"):
        for part in (FULL / "run").glob(ds + ".*-of-*.jsonl"):
            with part.open() as f:
                for r in map(json.loads, f):
                    if r["id"] in systems:
                        assert r["id"] not in earlier
                        earlier[r["id"]] = r["outputs"]["160"]["text"]
    assert len(earlier) == 22
    records = []
    stats = {}
    sentences = []
    for (s, ref, pos), previous in zip(references(), old, strict=True):
        u = s["id"]
        assert u == previous["id"] and u in systems
        assert wer(systems[u]["four"], "en") == wer(previous["current"], "en")
        methods = dict(**systems[u], dev=previous["bayes"])
        if u in earlier:
            methods["prior_sweep"] = earlier[u]
        outputs = {}
        for name, text in methods.items():
            err, ok = assess(text, ref, pos)
            counter = stats.setdefault(name, Counter())
            counter.update(
                n=1,
                errors=err,
                units=len(ref),
                whole=int(err == 0),
                hits=sum(t[0] for t in ok),
                total=len(pos),
            )
            outputs[name] = ok
        sources = [assess(previous[k], ref, pos)[1] for k in SYSTEM[:4]]
        for i, (ix, words) in enumerate(pos):
            r = dict(number=previous["number"], position=ix, target=" ".join(words))
            for k in (*systems[u], "dev", "prior_sweep"):
                hit, aligned = outputs[k][i] if k in outputs else (None, None)
                r[k + "_hit"] = int(hit) if hit is not None else None
                r[k] = aligned
            r["original_coverage"] = int(any(t[i][0] for t in sources))
            r["draft_coverage"] = int(r["original_coverage"] or r["draft_hit"])
            r["coverage"] = int(r["original_coverage"] or r["flash_hit"])
            records.append(r)
        sentences.append(dict(number=previous["number"], id=u, **methods, reference=previous["reference"]))
    assert len(records) == 25 and stats["four"]["units"] == 643 and stats["prior_sweep"]["total"] == 23
    assert stats["dev"]["hits"] == 25 and stats["four"]["hits"] == 5
    coverage = {k: sum(r[k] for r in records) for k in ("original_coverage", "draft_coverage", "coverage")}
    assert coverage["original_coverage"] == 19
    for k, v in stats.items():
        v["wer"] = round(100 * v["errors"] / v["units"], 4)
        print(k, dict(v))
    matched = [r for r in records if r["prior_sweep_hit"] is not None]
    paired = {k: sum(r[k] for r in matched) for k in ("prior_sweep_hit", "bayes_hit", "coverage", "dev_hit")}
    print("coverage", coverage, "paired23", paired)
    print("missed", [(r["number"], r["target"], r["bayes"]) for r in records if not r["bayes_hit"]])
    table(OUT / "positions.csv", records)
    (OUT / "sentences.json").write_text(json.dumps(sentences, ensure_ascii=False))
    (OUT / "totals.json").write_text(
        json.dumps(dict(metrics=stats, coverage=coverage, paired23=paired), indent=2)
    )


def margin(seq, decision, ref, pos):
    """Minimum single-segment substitution that repairs this one target."""
    traces = decision["segments"]
    chosen = [s["texts"][d["index"]] for s, d in zip(seq, traces, strict=True)]
    assert join(chosen) == decision["texts"][0]
    choices = []
    for m, (s, d) in enumerate(zip(seq, traces, strict=True)):
        win = d["index"]
        for i, t in enumerate(s["texts"]):
            if i == win:
                continue
            trial = join(chosen[:m] + [t] + chosen[m + 1 :])
            if not assess(trial, ref, [pos])[1][0][0]:
                continue
            dr = d["reads"][i] - d["reads"][win]
            dl = decision["weight"] * (d["losses"][i] - d["losses"][win])
            cost = d["costs"][i] - d["costs"][win]
            assert abs(cost - dr - dl) < 1e-6 and cost >= 0
            choices.append((cost, m, i, win, dr, dl))
    if not choices:
        return {}
    cost, m, i, win, dr, dl = min(choices)
    return dict(
        segment=m + 1,
        correct_path=SYSTEM[i],
        selected_path=SYSTEM[win],
        read_delta=round(dr, 5),
        lm_delta=round(dl, 5),
        cost_delta=round(cost, 5),
    )


def shared_queries():
    """Pair by sentence, scope and exact public query. Preserve repeated calls across sentences."""
    from audit_devfull_evidence import collect, digest, replies, task
    from audit_devfull_repeat import cases
    from audit_live24_editions import EditionSources

    old = EditionSources(LIVE / "fresh4", LIVE / "fresh4", LIVE / "enhancedStrict4", distinct=True)
    log = read(LIVE / "enhancedStrict4" / "attempts.json")
    primary, extra = replies("repeat25-base"), replies("repeat25-ed")
    counts = {}
    totals = Counter()
    for n, ((q, r), record) in enumerate(zip(cases(), log, strict=True), 1):
        assert record["n"] == n
        before = {}
        for scope in record["calls"]:
            src = (
                old.editions
                if scope in {"edition", "term"}
                else old.extra
                if scope.startswith("source_")
                else old.base
            )
            item = src[n, scope.removeprefix("source_")]
            before[scope, item["query"]] = item["hits"]
        now = {}
        retry = collect(q["ds"], q, r, primary)[0]
        for job, results in [(task(q["ds"], q, r), primary), (retry, extra)]:
            if job:
                for scope, query in job["calls"]:
                    now[scope, query] = results[digest(job)]["results"][scope]["hits"]
        totals.update(dev=len(before), new=len(now))
        for key in sorted(before.keys() & now.keys()):
            c = counts.setdefault(key[0], Counter())
            c.update(
                paired=1,
                identical_hits=before[key] == now[key],
                same_ordered_urls=[h["url"] for h in before[key]] == [h["url"] for h in now[key]],
            )
            for tag, entries in [("dev", before[key]), ("new", now[key])]:
                c[tag + "_nonempty"] += int(bool(entries))
                c[tag + "_gutenberg"] += int(
                    any(h["site"] == "gutenberg.org" or h["site"].endswith(".gutenberg.org") for h in entries)
                )
    counts["all"] = Counter()
    for k, c in counts.items():
        if k != "all":
            counts["all"].update(c)
    records = [
        dict(
            scope=k,
            **{
                name: v[name]
                for name in (
                    "paired",
                    "dev_nonempty",
                    "new_nonempty",
                    "dev_gutenberg",
                    "new_gutenberg",
                    "identical_hits",
                    "same_ordered_urls",
                )
            },
        )
        for k, v in sorted(counts.items())
    ]
    table(OUT / "matched-queries.csv", records)
    print("queries", dict(totals), dict(counts["all"]))


def cross_report():
    import itertools
    from model.probability.bayes05 import normalize

    labels = ("dev", "new", "sx") if (DX / "cross" / "sx_new").is_dir() else ("dev", "new")
    results = {
        a + "_" + b: rows(*(DX / "cross" / (a + "_" + b) / (ds + ".jsonl") for ds in SIZES))
        for a, b in itertools.product(labels, (*labels, "gt"))
    }
    seqs = rows(*(DX / "acoustic" / "final" / "score" / (ds + ".jsonl") for ds in SIZES))
    oldprompts = {
        u: v for ds in SIZES for u, v in read(LIVE / "rb05final" / "distinct4" / ds / "contexts.json").items()
    }
    prompts = rows(*(DX / "run" / "final" / ds / "contexts.jsonl" for ds in SIZES))
    contexts = {"dev": oldprompts, "new": prompts}
    if "sx" in labels:
        contexts["sx"] = rows(
            *(DX.parent.parent / "repeat25" / "run" / "final" / ds / "contexts.jsonl" for ds in SIZES)
        )
    assert all(
        len(batch) == 24 and batch.keys() == seqs.keys() for batch in (*results.values(), *contexts.values())
    )
    stats = {k: Counter() for k in results}
    records = []
    keys = "segment correct_path selected_path read_delta lm_delta cost_delta".split()
    for (r, ref, positions), old in zip(references(), read(LIVE / "bayes05" / "distinct4.json"), strict=True):
        u = r["id"]
        assert u == old["id"] and results["dev_dev"][u]["texts"] == [old["bayes"]]
        seq = seqs[u]["fifth"] or seqs[u]["placebo"]
        values = {}
        for name, group in results.items():
            text = group[u]["texts"][0]
            errors, hits = assess(text, ref, positions)
            stats[name].update(
                n=1, errors=errors, units=len(ref), whole=int(not errors), hits=sum(x[0] for x in hits)
            )
            values[name] = hits
        for i, (ix, target) in enumerate(positions):
            row = dict(number=old["number"], position=ix, target=" ".join(target))
            for name, hits in values.items():
                row[name + "_hit"] = int(hits[i][0])
                row[name] = hits[i][1]
            for name, src in contexts.items():
                passage = src[u]["text"].split("\n")[1]
                row[name + "_evidence_units"] = len(passage.split())
                match = " " + normalize(row["target"]) + " "
                row[name + "_literal_in_evidence"] = int(match in " " + passage + " ")
                row[name + "_chapter"] = int(src[u]["supplement"])
            same = all([s[k] for s in old["segments"]] == [s[k] for s in seq] for k in ("texts", "reads"))
            row.update(same_paths_and_read=int(same), dev_delta_same_pair=None)
            row.update(dict.fromkeys(keys))
            if not row["new_new_hit"]:
                row.update(margin(seq, results["new_new"][u], ref, (ix, target)))
                if same and row["segment"]:
                    before = results["dev_dev"][u]["segments"][row["segment"] - 1]["costs"]
                    ci, wi = (SYSTEM.index(row[k]) for k in ("correct_path", "selected_path"))
                    row["dev_delta_same_pair"] = round(before[ci] - before[wi], 5)
            records.append(row)
    assert len(records) == 25 and stats["dev_dev"]["hits"] == 25
    for name, v in stats.items():
        v["wer"] = round(100 * v["errors"] / v["units"], 4)
        print(name, dict(v))
    for q in records:
        if not q["new_new_hit"]:
            print(
                q["number"],
                q["target"],
                "dev_new",
                q["dev_new_hit"],
                "new_dev",
                q["new_dev_hit"],
                "literal",
                q["dev_literal_in_evidence"],
                q["new_literal_in_evidence"],
                q["cost_delta"],
            )
    table(OUT / "cross.csv", records)
    table(OUT / "cross-totals.csv", [dict(condition=k, **v) for k, v in stats.items()])


def history_report():
    """Score after the matched-context outputs have been sealed."""
    rows_by_id = rows(*(DX / "history" / (ds + ".jsonl") for ds in SIZES))
    seqs = rows(*(DX / "acoustic" / "final" / "score" / (ds + ".jsonl") for ds in SIZES))
    assert len(rows_by_id) == 24 and rows_by_id.keys() == seqs.keys()
    totals = {}
    records = []
    for n, (r, ref, positions) in enumerate(references(), 1):
        u = r["id"]
        seq = seqs[u]["fifth"] or seqs[u]["placebo"]
        conditions = rows_by_id[u]["conditions"]
        assert len(conditions) == 8
        for name, row in conditions.items():
            output = selected(seqs[u], row)
            assert row["history"] + row["evidence"] == row["context_units"] <= 160
            errors, hits = assess(output, ref, positions)
            totals.setdefault(name, Counter()).update(
                n=1, errors=errors, units=len(ref), hits=sum(x[0] for x in hits)
            )
            for (i, target), (ok, shown) in zip(positions, hits, strict=True):
                record = dict(
                    number=n,
                    position=i,
                    target=" ".join(target),
                    condition=name,
                    history=row["history"],
                    evidence=row["evidence"],
                    aligned=shown,
                    hit=int(ok),
                )
                record.update(
                    dict.fromkeys(
                        ("segment", "correct_path", "selected_path", "read_delta", "lm_delta", "cost_delta")
                    )
                )
                if not ok:
                    record.update(margin(seq, row, ref, (i, target)))
                records.append(record)
        for label in ("short", "equal", "long"):
            a, b = [conditions[label + "_" + k] for k in ("archive", "live")]
            assert a["history"] == b["history"]
            if label != "short":
                assert a["evidence"] == b["evidence"]
    assert len(records) == 25 * 8
    table(OUT / "history.csv", records)
    table(OUT / "history-totals.csv", [dict(condition=k, **v) for k, v in totals.items()])
    print("paired lengths", [(k, v["hits"], v["errors"]) for k, v in totals.items()])


if __name__ == "__main__":
    os.umask(0o077)
    assert "GUXIAOYU_AISPEECH_AIP_KEY" not in os.environ and __debug__
    evaluate()
    if (DX / "history").is_dir():
        history_report()
    if (DX / "cross").is_dir():
        cross_report()
        shared_queries()
