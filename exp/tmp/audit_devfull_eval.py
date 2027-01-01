# 实验目的：冻结全部复选结果后，逐句计算两套全量错误率，并复核同一批音频上的关键词覆盖。
# Corpus    | Units  | Metric | Original | Four Bayes | Five Bayes | Error delta vs four
# LS-clean  |  53027 | WER    |   1.522% |     1.746% |     1.718% |                 -15
# ASRU-test | 203878 | MER    |   7.171% |    11.761% |    11.892% |                +266
"""Offline paired scoring. This is the only stage after projection that opens current labels."""

import argparse
import hashlib
import json
import os
from collections import Counter

from audit_devfull_assemble import batches
from audit_devfull_plan import DX, ROOT, SIZES, line, plans, source
from audit_fifth_base import corpus_dir, join, language, order, read, rows, sha, wer
from audit_fifth_report import occurrence, trace
from audit_full05_eval import check_paths, exact_oracle, paired, table

from eval.postedit import parse
from model.probability.bayes05 import decode, normalize

REPORT = DX / "report"


def four_choice(seq, decision):
    path = []
    for s, loss in zip(seq, decision["losses"], strict=True):
        assert len(s["texts"]) == len(s["reads"]) == len(loss) == 4
        path.append(
            min(range(4), key=lambda j: (s["reads"][j] + 2.5 * loss[j], s["reads"][j], s["texts"][j]))
        )
    text = join(s["texts"][k] for s, k in zip(seq, path, strict=True))
    if path != decision["indices"] or text != decision["text"]:
        raise ValueError("Changed four-way decoding")
    return text


def summary(ds, reports):
    n = sum(r["n"] for r in reports)
    metrics = []
    for k in reports[0]["sd"]:
        s, d, i = [sum(r["sd"][k][j] for r in reports) for j in range(3)]
        er = sum(r["errors"][k] for r in reports)
        assert s + d + i == er
        metrics.append(
            dict(
                dataset=ds,
                method=k,
                utterances=len(reports),
                metric="WER" if ds == "LS-clean" else "MER",
                units=n,
                errors=er,
                S=s,
                D=d,
                I=i,
                rate=round(100 * er / n, 6),
                whole=sum(not r["errors"][k] for r in reports),
            )
        )
    return metrics


def evaluate(ds):
    lang = language(ds)
    parts = lambda k: sorted((DX / k).glob(ds + ".*-of-*.jsonl"))
    selected = rows(DX / "final" / (ds + ".jsonl"))
    version = sha(DX / "final" / (ds + ".jsonl"))
    prompts = rows(DX / "prompts" / (ds + ".jsonl"))
    stamp = sha(DX / "prompts" / (ds + ".jsonl"))
    decisions = rows(*parts("run"))
    inputs = source(ds)
    raw = plans(ds, inputs)
    base = rows(ROOT.parent / "base" / (ds + ".jsonl"))
    earlier = rows(ROOT / "report" / (ds + ".jsonl"))
    assert all(v.keys() == inputs.keys() for v in (selected, prompts, decisions, base, earlier, raw))
    assert len(inputs) == SIZES[ds]
    gold = rows(corpus_dir(ds) / (ds + ".jsonl"))
    dev = {r["id"]: r for r in read(ROOT.parent / "live24/bayes05/distinct4.json")}
    old_history = (
        {r["id"]: r["history"] for r in read(ROOT.parent / "live24/bayes05/playback.json")["entries"]}
        if ds == "LS-clean"
        else {}
    )
    assert gold.keys() == inputs.keys()
    counts = Counter()
    for lo, hi, path in batches(ds):
        for r in map(json.loads, path.open()):
            assert r["candidate"] == selected[r["id"]]
            counts.update(r["web"])
            counts.update(sent_utterances=bool(r["web"].get("sent")), hit_utterances=bool(r["web"].get("ok")))
    reports = []
    targets = []
    seen = set()
    for part in parts("acoustic"):
        with part.open() as fp:
            for row in map(json.loads, fp):
                u = row["id"]
                assert u not in seen and row["diag"]["fresh"]
                seen.add(u)
                z, c, p, decision = base[u], selected[u], prompts[u], decisions.pop(u)
                assert decision["row_hash"] == row["row_hash"] == version and decision["prompt_file"] == stamp
                assert decision["context_sha256"] == hashlib.sha256(p["text"].encode()).hexdigest()
                assert z["hyp"] == inputs[u]["hyp"] and c["texts"] == [row["edited"]]
                assert decision["weight"] == 2.5 and decision["context_units"] <= 160
                seq = row["fifth"] or row["placebo"]
                inherited = check_paths(z, row, seq, lang)
                pred, detail = decode(seq, [s["losses"] for s in decision["segments"]])
                assert decision["texts"] == [pred] and detail == decision["segments"]
                first = raw[u]["draft"]
                texts = dict(
                    official=z["hyp"],
                    draft=parse(z["hyp"], first, lang)[0] if first and not first.get("failure") else z["hyp"],
                    flash=row["edited"],
                    four=four_choice(row["four"], decision["four"]),
                    bayes=pred,
                )
                ref = wer(gold[u]["text"], lang)
                trans = {k: wer(t, lang) for k, t in texts.items()}
                costs = {k: trace(ref, t)[0] for k, t in trans.items()}
                old = earlier[u]
                assert len(ref) == old["n"] and list(costs["official"]) == old["sd"]["official"]
                costs["prior_sweep"] = old["sd"]["160"]
                errs = {k: sum(t) for k, t in costs.items()}
                oracle = exact_oracle(ref, seq, lang, min(errs["flash"], errs["bayes"]))
                assert oracle <= errs["bayes"]
                reports.append(
                    dict(
                        id=u,
                        group=order(ds, u)[0],
                        n=len(ref),
                        sd=costs,
                        errors=errs,
                        oracle4=old["oracle4"],
                        oracle5=oracle,
                    )
                )
                counts.update(
                    utterances=1,
                    segments=len(seq),
                    selected_fifth=sum(d["index"] == 4 for d in detail),
                    raw_asr_differences=inherited,
                    history=bool(inputs[u]["history"]),
                    retained_prior=bool(p["passage"]),
                    chapter=p["supplement"],
                    reused_draft=raw[u]["reused"],
                    draft_fail=bool(raw[u].get("skip")),
                    valid_edits=c["reason"] == "edit",
                    spell_fail=bool(raw[u].get("spell", {}).get("failure")),
                    source_fail=bool(raw[u].get("source", {}).get("failure")),
                    attested=c.get("verified_count", 0),
                    number=c.get("number_accepted", False),
                )
                if u in dev:
                    assert z["hyp"] == dev[u]["current"]
                    for marker in dev[u]["markers"]:
                        t = tuple(marker["target"].split())
                        ix = marker["position"]
                        assert tuple(ref[ix : ix + len(t)]) == t
                        avail = [
                            occurrence(ref, ix, t, wer(x, lang))[0] for x in [*z["sources"], row["edited"]]
                        ]
                        res = dict(
                            number=dev[u]["number"],
                            position=ix,
                            target=marker["target"],
                            covered4=max(avail[:4]),
                            covered5=max(avail),
                        )
                        past = inputs[u]["history"]
                        key = " " + normalize(marker["target"]) + " "
                        evidence = p["text"].split("\n")[1]
                        res.update(
                            dev_history_size=len(old_history[u].splitlines()),
                            history_size=len(past.splitlines()),
                            same_history=int(old_history[u] == past),
                            history_literal=int(key in " " + normalize(past) + " "),
                            evidence_literal=int(key in " " + evidence + " "),
                            chapter=int(p["supplement"]),
                        )
                        for k, v in trans.items():
                            res["hit_" + k], res["word_" + k] = occurrence(ref, ix, t, v)
                        targets.append(res)
    assert not decisions and seen == inputs.keys()
    assert len(targets) == (12 if ds == "LS-clean" else 0)
    assert counts["sent"] + counts["restricted"] == counts["logical"]
    assert counts["ok"] + counts["empty"] + counts["error"] == counts["sent"]
    checks = summary(ds, reports)
    comparisons = paired(
        ds,
        reports,
        [("bayes", k) for k in ("official", "four", "draft", "flash", "prior_sweep")] + [("flash", "draft")],
    )
    REPORT.mkdir(exist_ok=True)
    with (REPORT / (ds + ".jsonl")).open("w") as out:
        out.writelines(line(r) for r in reports)
    table(REPORT / (ds + "-summary.csv"), checks)
    table(REPORT / (ds + "-paired.csv"), comparisons)
    if targets:
        table(REPORT / (ds + "-positions.csv"), sorted(targets, key=lambda t: (t["number"], t["position"])))
    totals = dict(
        metrics=checks,
        paired=comparisons,
        counts=counts,
        oracle_errors={k: sum(r[k] for r in reports) for k in ("oracle4", "oracle5")},
        targets=len(targets),
        target_hits={
            k: sum(r[k] for r in targets)
            for k in (
                "covered4",
                "covered5",
                "hit_official",
                "hit_draft",
                "hit_flash",
                "hit_four",
                "hit_bayes",
            )
        },
    )
    (REPORT / (ds + "-summary.json")).write_text(json.dumps(totals, indent=2))
    print(ds, [(r["method"], r["errors"], r["units"], r["rate"]) for r in checks], flush=True)
    print("counts", dict(counts), "positions", totals["target_hits"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    assert "GUXIAOYU_AISPEECH_AIP_KEY" not in os.environ and __debug__
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=SIZES)
    evaluate(p.parse_args().ds)
