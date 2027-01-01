# 实验目的：在预测冻结后计算四个完整数据集的 WER 或 MER、检索裁剪的配对差值及原开发位置的独立复测。
# Dataset          | LS-clean | LS-other | ASRU-test | TALCS-test
# Utterances       |     2620 |     2939 |     16152 |      15000
# Primary errors   |      879 |     1756 |     17954 |      78921
"""Offline evaluation with the Table 2 normalizer, only after all model inputs are frozen."""

import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import editdistance
import numpy as np
from audit_fifth_base import (
    corpus_dir,
    join,
    language,
    line,
    order,
    read,
    rows,
    sha,
    wer,
)
from audit_fifth_report import branch, occurrence, seg_oracle, trace
from audit_full05_controls import Controls
from audit_full05_draft import get

from eval.postedit import parse
from model.probability.bayes05 import UNIT, context

ROOT = Path(os.environ["FULL05"])
REPORT = ROOT / "report"
PREVIEW = ROOT.parent / "live24" / "bayes05"
N = {"LS-clean": 2620, "LS-other": 2939, "ASRU-test": 16152, "TALCS-test": 15000}
MAIN = "160"
METHODS = [
    "official",
    "baseline",
    "direct",
    "draft",
    "edited",
    "four",
    "none",
    "history",
    "retrieval",
    "full",
    "half",
    "64",
    "96",
    "128",
    "160",
    "256",
    "history_last",
    "no_web",
    "no_local",
    "guard5",
    "guard_placebo",
    "placebo",
    "offline5",
]
CONTROLS = ("full", "four", "baseline", "none", "history", "no_web", "no_local")
# Separate the extra path, its corrected text and the decision to use web evidence.
SUPPLEMENT = (
    ("placebo", "four"),
    ("160", "placebo"),
    ("160", "offline5"),
    ("no_web", "offline5"),
    ("160", "no_web"),
    ("guard_placebo", "baseline"),
    ("guard5", "guard_placebo"),
    ("guard5", "baseline"),
    ("edited", "draft"),
)


def table(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def judge(seq, v):
    path = []
    for s, losses in zip(seq, v["losses"], strict=True):
        read, t = s["reads"], s["texts"]
        assert len(losses) == len(t) == len(read) == 5
        path.append(min(range(5), key=lambda i: (read[i] + 2.5 * losses[i], read[i], t[i])))
    txt = join(s["texts"][i] for s, i in zip(seq, path, strict=True))
    assert path == v["indices"] and txt == v["text"] and v["tokens"] <= 4096
    return txt


def verify_half(row, history, post, outputs, seq):
    """Independent check of the retained suffix, untouched history and five-way cost."""
    h, ev, empty = context(history, post["public_prior"], None).split("\n")
    matches = list(UNIT.finditer(ev))
    cut = matches[len(matches) // 2].start() if matches else 0
    text = h + "\n" + ev[cut:] + "\n"
    key = hashlib.sha256(text.encode()).hexdigest()
    assert not empty and key == row["context_sha256"] and row["weight"] == 2.5
    assert row["context_units"] == outputs["history"]["units"] + (outputs["retrieval"]["units"] + 1) // 2
    for r, z in zip(row["segments"], seq, strict=True):
        assert r["reads"] == z["reads"]
        assert r["costs"] == [a + 2.5 * b for a, b in zip(r["reads"], r["losses"], strict=True)]
    info = dict(
        text=row["texts"][0],
        indices=[s["index"] for s in row["segments"]],
        losses=[s["losses"] for s in row["segments"]],
        sha=key,
        units=row["context_units"],
        tokens=row["context_tokens"],
    )
    if key == outputs["full"]["sha"]:
        assert outputs["full"] == info
    return info


def exact_oracle(ref, seq, lang, known):
    """English number and contraction normalization crosses segment boundaries."""
    if not known:
        return 0
    if lang == "zh-en":
        # MER simply tokenizes a space-separated stream of Han and Latin units.
        # This preserves segment boundaries and permits a dynamic program.
        return seg_oracle(ref, seq, lang)
    options = [list(dict.fromkeys(s["texts"])) for s in seq]
    best = known
    for parts in product(*options):
        error = editdistance.eval(ref, wer(join(parts), lang))
        best = min(best, error)
        if not best:
            break
    return best


def check_paths(z, r, seq, lang):
    """Check all five streams after rejoining. Count pre-existing raw ASR differences separately."""

    def reconstruct(parts, index):
        return wer(join(s["texts"][index] for s in parts), lang)

    assert reconstruct(seq, 4) == wer(r["edited"], lang)
    assert reconstruct(r["placebo"], 4) == wer(z["hyp"], lang)
    assert len(z["sources"]) == 4
    changes = 0
    for i, original in enumerate(z["sources"]):
        release = reconstruct(z["segments"], i)
        assert all(reconstruct(parts, i) == release for parts in (r["four"], r["placebo"], seq))
        changes += int(release != wer(original, lang))
    return changes


def assemble(ds):
    lang = language(ds)
    base = rows(ROOT.parent / "base" / (ds + ".jsonl"))
    final = ROOT / "final" / (ds + ".jsonl")
    version = sha(final)
    controls = Controls(ds, version)
    post = rows(final)
    raw = rows(ROOT / "draft" / (ds + ".jsonl"))
    plans = rows(ROOT / "term" / (ds + ".jsonl"))
    gold = rows(corpus_dir(ds) / (ds + ".jsonl"))

    def parts(stage):
        return sorted((ROOT / stage).glob(ds + ".*-of-*.jsonl"))

    prompts = rows(*parts("run"))
    half = rows(ROOT / "half" / ds / "decisions.jsonl")
    data, history = get(ds)
    assert data.keys() == half.keys() == prompts.keys()
    dev = {r["id"]: r for r in read(PREVIEW / "distinct4.json")}
    keys = base.keys()
    assert (
        len(keys) == N[ds]
        and keys == post.keys() == raw.keys() == plans.keys() == gold.keys() == prompts.keys()
    )
    seen = set()
    target = []
    reports = []
    status = Counter()
    usage = Counter()
    out = REPORT / (ds + ".jsonl")
    with out.with_suffix(".part").open("w") as f:
        for path in parts("acoustic"):
            for r in map(json.loads, path.open()):
                u = r["id"]
                assert u in keys and u not in seen and r["diag"]["fresh"]
                seen.add(u)
                z, sc, final = base[u], prompts.pop(u), post[u]
                assert r["row_hash"] == sc["row_hash"] == version and sc["weight"] == 2.5
                q = raw[u]["raw"] or {}
                ref = wer(gold[u]["text"], lang)
                seq = r["fifth"] or r["placebo"]
                assert final["texts"] == [r["edited"]]
                inherited = check_paths(z, r, seq, lang)
                names = dict(
                    official=z["hyp"],
                    edited=r["edited"],
                    four=sc["four"],
                    direct=q["generated"].strip() if q.get("finish") == "stop" else z["hyp"],
                    draft=parse(z["hyp"], q, lang)[0] if q else z["hyp"],
                    baseline=branch(r["four"], 4, lang)[0],
                    guard5=branch(seq, 5, lang)[0],
                    guard_placebo=branch(r["placebo"], 5, lang)[0],
                )
                names["placebo"], names["offline5"] = controls.evaluate(
                    z["hyp"], names["draft"], r, sc["outputs"]
                )
                if not final["web_prior"]:
                    assert names["offline5"] == sc["outputs"]["160"]["text"]
                # Direct control is raw output for completed requests, separate from the validated candidate.
                assert data[u] == z["hyp"]
                sc["outputs"]["half"] = verify_half(half.pop(u), history[u][1], final, sc["outputs"], seq)
                for key, v in sc["outputs"].items():
                    names[key] = judge(seq, v)
                    if key.isdigit():
                        assert v["units"] <= int(key)
                assert set(names) == set(METHODS)
                trans = {k: wer(t, lang) for k, t in names.items()}
                unique = {t: trace(ref, t)[0] for t in set(trans.values())}
                errs = {k: sum(unique[t]) for k, t in trans.items()}
                nt = {k: v["tokens"] for k, v in sc["outputs"].items()}
                group = order(ds, u)[0]
                status.update(
                    rows=1,
                    raw_asr_differences=inherited,
                    raw_asr_utterances=int(inherited > 0),
                    local=int(bool(final["local_prior"])),
                    web=int(bool(final["web_prior"])),
                    requests=int("token" in plans[u]),
                    restricted=int(final["web_status"] in ("blocked", "restricted")),
                    decisions=int("usage" in plans[u]),
                    edited=int(r["edited"] != z["hyp"]),
                    tool_change=int(bool(final["integration"]) and r["edited"] != names["draft"]),
                    tool_changed_transcript=int(trans["offline5"] != trans[MAIN]),
                    abstain=int(final["reason"] not in ("edit", "same")),
                    empty=int(not z["hyp"].strip()),
                    draft_rejected=int(bool(raw[u].get("failure"))),
                    draft_ok=int(q.get("finish") == "stop"),
                    invalid_usage=int(raw[u].get("failure") == "invalid_usage"),
                    bad_request=int(raw[u].get("failure") == "bad_request"),
                    empty_result=int(final["web_status"] == "empty"),
                    cutoff=int(q.get("finish") == "length"),
                    plan_fail=int(bool(plans[u].get("usage", {}).get("failure"))),
                    web_fail=int(final["web_status"] == "error"),
                    integrated=int(bool(final["integration"])),
                    integration_failed=int(final["web_status"] == "integration_failed"),
                )
                for part in [q, plans[u].get("usage", {}), final["integration"]]:
                    usage.update({k: part.get(k, 0) for k in ("requests", "input_tokens", "output_tokens")})
                status.update(
                    segments=len(seq),
                    changed_by_cut=int(trans[MAIN] != trans["full"]),
                    selected_steps=sum(i == 4 for i in sc["outputs"][MAIN]["indices"]),
                )
                ora4 = exact_oracle(ref, r["four"], lang, min(errs["baseline"], errs["four"]))
                ora5 = exact_oracle(ref, seq, lang, min(errs[k] for k in ("guard5", *nt)))
                record = dict(
                    id=u,
                    group=group,
                    n=len(ref),
                    errors=errs,
                    tokens=nt,
                    development=u in dev,
                    oracle4=ora4,
                    oracle5=ora5,
                    sd={k: unique[v] for k, v in trans.items()},
                )
                f.write(line(record))
                reports.append(record)
                if u in dev:
                    old = dev[u]
                    assert z["hyp"] == old["current"] and tuple(ref) == tuple(wer(old["reference"], lang))
                    for m in old["markers"]:
                        tokens = tuple(m["target"].split())
                        start = m["position"]
                        assert tuple(ref[start : start + len(tokens)]) == tokens
                        avail = [
                            occurrence(ref, start, tokens, wer(t, lang))[0]
                            for t in [*z["sources"], r["edited"]]
                        ]
                        row = dict(
                            dataset=ds,
                            number=old["number"],
                            target=m["target"],
                            covered4=max(avail[:4]),
                            covered5=max(avail),
                        )
                        for k in (
                            "official",
                            "baseline",
                            "direct",
                            "draft",
                            "edited",
                            "four",
                            "placebo",
                            "offline5",
                            "no_web",
                            "guard5",
                            "full",
                            "half",
                            "none",
                            MAIN,
                        ):
                            ok, actual = occurrence(ref, start, tokens, trans[k])
                            row["hit_" + k], row["word_" + k] = ok, actual
                        target.append(row)
                if len(seen) % 2000 == 0:
                    print("scored", ds, len(seen))
    controls.check()
    assert seen == keys and not prompts and not half
    assert (
        sum(r["errors"]["official"] for r in reports)
        == read(ROOT.parent / "base" / (ds + ".meta.json"))["counts"]["errors"]
    )
    out.with_suffix(".part").replace(out)
    return (
        reports,
        target,
        dict(
            dataset=ds,
            **status,
            api_calls=usage["requests"],
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
        ),
    )


def compare(ds, reports, main=MAIN, controls=CONTROLS):
    normalizer = sum(r["n"] for r in reports)
    metric = "WER" if ds.startswith("LS-") else "MER"
    results = []
    for key in METHODS:
        err = [r["errors"][key] for r in reports]
        count = sum(err)
        tokens = [r["tokens"][key] for r in reports if key in r["tokens"]]
        s, d, i = (int(v) for v in np.sum([r["sd"][key] for r in reports], axis=0))
        assert s + d + i == count
        results.append(
            dict(
                dataset=ds,
                metric=metric,
                method=key,
                n=len(err),
                units=normalizer,
                errors=count,
                rate=round(100 * count / normalizer, 5),
                sub=s,
                delete=d,
                insert=i,
                exact=sum(x == 0 for x in err),
                mean_tokens=round(sum(tokens) / len(tokens), 2) if tokens else "",
                p95_tokens=int(np.percentile(tokens, 95)) if tokens else "",
            )
        )
    for k in ("oracle4", "oracle5"):
        count = sum(r[k] for r in reports)
        results.append(
            {
                **dict.fromkeys(results[0], ""),
                **dict(
                    dataset=ds,
                    metric=metric,
                    method=k,
                    n=len(reports),
                    units=normalizer,
                    errors=count,
                    rate=round(100 * count / normalizer, 5),
                ),
            }
        )
    return results, paired(ds, reports, [(main, c) for c in controls])


def paired(ds, reports, pairs):
    normalizer = sum(r["n"] for r in reports)
    metric = "WER" if ds.startswith("LS-") else "MER"
    groups = defaultdict(lambda: np.zeros(1 + len(pairs), dtype=np.int64))
    for r in reports:
        er = r["errors"]
        groups[r["group"]] += np.asarray([r["n"]] + [er[m] - er[c] for m, c in pairs])
    matrix = np.stack(list(groups.values()))
    rng = np.random.default_rng(20270101)
    blocks = []
    for _ in range(100):
        m = matrix[rng.integers(len(groups), size=(100, len(groups)))].sum(axis=1)
        blocks.append(100 * m[:, 1:] / m[:, 0:1])
    lo, hi = np.percentile(np.vstack(blocks), [2.5, 97.5], axis=0)
    comparisons = []
    for j, (main, k) in enumerate(pairs):
        control = np.array([r["errors"][k] for r in reports])
        test = np.array([r["errors"][main] for r in reports])
        delta = int(test.sum() - control.sum())
        comparisons.append(
            dict(
                dataset=ds,
                metric=metric,
                control=k,
                method=main,
                units=normalizer,
                groups=len(groups),
                improved=int((test < control).sum()),
                worse=int((test > control).sum()),
                difference=delta,
                pp=round(100 * delta / normalizer, 5),
                low=round(lo[j], 5),
                high=round(hi[j], 5),
            )
        )
    return comparisons


def score(ds):
    reports, target, status = assemble(ds)
    metrics, deltas = compare(ds, reports)
    half = paired(ds, reports, [("half", "full")])
    components = paired(ds, reports, SUPPLEMENT)
    summary = {r["method"]: r for r in metrics}
    for pair in components:
        for k in ("method", "control"):
            x = summary[pair[k]]
            pair[k + "_rate"] = x["rate"]
            pair[k + "_errors"] = x["errors"]
        assert pair["difference"] == pair["method_errors"] - pair["control_errors"]
    table(REPORT / (ds + "-components.csv"), components)
    table(REPORT / (ds + "-halving.csv"), half)
    print("half minus full", half[0])
    table(REPORT / (ds + "-metrics.csv"), metrics)
    table(REPORT / (ds + "-deltas.csv"), deltas)
    if target:
        table(REPORT / (ds + "-targets.csv"), target)
    table(REPORT / (ds + "-coverage.csv"), [status])
    held = [r for r in reports if not r["development"]]
    if len(held) != len(reports):
        table(REPORT / (ds + "-held.csv"), compare(ds, held)[0])
    print(ds, status)
    for r in metrics:
        print(r["method"], r["errors"], r["rate"], r["mean_tokens"])
    print(deltas[0])


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        assert ds in N
        score(ds)
