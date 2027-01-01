# 实验目的：对齐同一批样本，分离增加一路、模型纠错、分段与长度上限变化的影响，并统计目标词命中。
# Main prompt C | Units     | Extra stream alone | Net from editing | Total error change
# English WER   | 1,123,277 |                 -2 |             -261 |               -263
# Mixed MER     |   538,909 |                -96 |              -25 |               -121
# Meeting MER   |   209,075 |                -15 |              +10 |                 -5
"""Evaluate only saved decisions. Neither the generator nor the scorer imports this file."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict

import editdistance
import numpy as np
from audit_fifth_base import (
    ALI,
    BASE,
    MIX,
    RUN,
    SYSTEMS,
    TESTS,
    X,
    corpus_dir,
    error_controls,
    join,
    language,
    line,
    order,
    paired_path,
    pick,
    read,
    rows,
    save,
    sha,
    wer,
)
from audit_fifth_generate import FORMAT
from audit_fifth_parse import available

TARGETS = (
    "invalides",
    "horace",
    "apomorphine",
    "dumas",
    "zemstvos",
    "rufus",
    "mingoes",
    "peppino",
    "treddleston",
    "abbe conti",
    "quinson",
    "sharduris",
    "wylder",
)
# Same spelling but not the original poet or the Russian institution.
OTHER_SENSE = {
    "5142-36377-0000": "author",
    "8280-266249-0029": "given name",
    "aeb50c6146f90bd32d147c5d4775c21d-47": "company",
}
METHODS = (
    "official",
    "four",
    "raw",
    "edited",
    "placebo",
    "fifth",
    "freeze4",
    "edit_only",
    "acoustic4",
    "acoustic5",
    "read_archive",
    "read4",
    "read_placebo",
    "read5",
)
CONTRASTS = (
    ("four", "fifth"),
    ("placebo", "fifth"),
    ("four", "placebo"),
    ("four", "edited"),
    ("four", "freeze4"),
    ("four", "edit_only"),
    ("acoustic4", "acoustic5"),
    ("official", "fifth"),
    ("read4", "read5"),
    ("read_placebo", "read5"),
    ("read4", "read_placebo"),
)
REPORT = RUN / "report"


def write_csv(path, cols, data):
    def safe(x):
        return "'" + x if isinstance(x, str) and x.lstrip().startswith(("=", "-", "+", "@")) else x

    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        table = csv.writer(fh, lineterminator="\n")
        table.writerow(cols)
        for row in data:
            table.writerow([safe(v) for v in row])


def trace(ref, hyp):
    """Mirror the archived diagonal, deletion, insertion tie order."""
    if ref == hyp:
        return (0, 0, 0), list(range(len(ref)))
    dp = [list(range(len(hyp) + 1))]
    for i, x in enumerate(ref, 1):
        prev = dp[-1]
        row = [i]
        for j, y in enumerate(hyp, 1):
            row.append(min(prev[j - 1] + (x != y), prev[j] + 1, row[-1] + 1))
        dp.append(row)
    i, j = len(ref), len(hyp)
    sub = delete = ins = 0
    where = [None] * len(ref)
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            sub += int(ref[i - 1] != hyp[j - 1])
            i -= 1
            j -= 1
            where[i] = j
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
            delete += 1
        else:
            assert j and dp[i][j] == dp[i][j - 1] + 1
            ins += 1
            j -= 1
    assert sub + delete + ins == dp[-1][-1] == editdistance.eval(ref, hyp)
    return (sub, delete, ins), where


def occurrence(ref, pos, tokens, hyp):
    """An occurrence is correct only when all reference units match contiguously."""
    _, indices = trace(ref, hyp)
    js = indices[pos : pos + len(tokens)]
    ok = (
        None not in js
        and js[-1] - js[0] == len(tokens) - 1
        and all(hyp[j] == x for j, x in zip(js, tokens, strict=True))
    )
    aligned = " ".join(hyp[j] if j is not None else "∅" for j in js)
    return int(ok), aligned


def target_hits(ds, uid, ref, words):
    for target in TARGETS:
        tokens = tuple(target.split())
        for i, t in enumerate(ref):
            if t != tokens[0] or ref[i : i + len(tokens)] != tokens:
                continue
            hit, form = {}, {}
            for k, hyp in words.items():
                hit[k], form[k] = occurrence(ref, i, tokens, hyp)
            anywhere = {
                k: int(any(hyp[p : p + len(tokens)] == tokens for p in range(len(hyp))))
                for k, hyp in words.items()
            }
            assert all(not v or anywhere[k] for k, v in hit.items())
            yield dict(
                dataset=ds,
                id=uid,
                target=target,
                index=i,
                hits=hit,
                forms=form,
                anywhere=anywhere,
                other_sense=OTHER_SENSE.get(uid, ""),
                any4=int(any(hit[k] for k in SYSTEMS)),
            )


def seg_oracle(ref, segments, lang):
    # The set of allowed paths can change when the fifth stream changes consensus cuts.
    state = list(range(len(ref) + 1))
    for s in segments:
        choices = []
        for units in {wer(t, lang) for t in s["texts"]}:
            cur = state
            for x in units:
                row = [cur[0] + 1]
                for j, y in enumerate(ref, 1):
                    row.append(min(cur[j - 1] + (x != y), cur[j] + 1, row[j - 1] + 1))
                cur = row
            choices.append(cur)
        state = list(map(min, zip(*choices, strict=True)))
    return state[-1]


def select(seg, lang, freeze=False):
    ts, rs, nll = seg["texts"], seg["reads"], seg["losses"]
    assert len(rs) == len(ts) == len(nll)
    idx = pick(seg, nll, lang, freeze_cap=freeze)
    acoustic = min(range(len(rs)), key=lambda k: (rs[k], ts[k]))
    return idx, acoustic


def branch(seq, n, lang, freeze=False):
    hyps, reads = [], []
    unique = won = 0
    for s in seq:
        assert len(s["texts"]) == n
        i, j = select(s, lang, freeze)
        texts = s["texts"]
        hyps.append(texts[i])
        reads.append(texts[j])
        if n == 5:
            diff = wer(texts[4], lang) not in {wer(t, lang) for t in texts[:4]}
            unique += int(diff)
            won += int(diff and i == 4)
    return join(hyps), join(reads), unique, won


def boundaries(seq):
    assert seq[0]["start"] == 0 and all(a["end"] == b["start"] for a, b in zip(seq, seq[1:], strict=False))
    return [s["end"] for s in seq]


def read_path(seq, fixed):
    """Separate READ-only control. The legacy acoustic discount stays on one ASR."""
    chosen = []
    for part in seq:
        scores = [v * (0.95 if i == fixed else 1.0) for i, v in enumerate(part["reads"])]
        i = min(range(len(scores)), key=lambda i: (scores[i], i != fixed))
        chosen.append(part["texts"][i])
    # Only the legacy path mixer needs the extension worktree.
    from eval.segments import join_segments

    return join_segments(chosen)


def evaluate_row(ds, z, s, raw, truth, control, fixed, published_read):
    lang, uid = language(ds), z["id"]
    ref = wer(truth, lang)
    four, placebo, fifth = s["four"], s["placebo"], s["fifth"] or s["placebo"]
    c4, cp, cf = map(boundaries, (four, placebo, fifth))
    assert c4[-1] == cp[-1] == cf[-1]
    hyp = dict(official=z["hyp"], edited=s["edited"], raw=raw["generated"].strip())
    hyp["four"], hyp["acoustic4"], _, _ = branch(four, 4, lang)
    assert (hyp["official"] != hyp["four"]) == s["diag"]["different"]
    hyp["read_archive"] = read_path(z["segments"], fixed)
    if ds != ALI:
        assert hyp["read_archive"] == published_read, (ds, uid)
    for method, seq in (("read4", four), ("read_placebo", placebo), ("read5", fifth)):
        hyp[method] = read_path(seq, fixed)
    hyp["placebo"] = branch(placebo, 5, lang)[0]
    hyp["fifth"], hyp["acoustic5"], new, wins = branch(fifth, 5, lang)
    hyp["freeze4"] = branch(fifth, 5, lang, True)[0]
    hyp["edit_only"] = hyp["fifth"] if s["reason"] == "edit" else hyp["four"]
    assert (s["reason"] == "edit") == (s["fifth"] is not None)
    if not s["fifth"]:
        assert hyp["placebo"] == hyp["fifth"]
    flags = dict(
        segments4=len(four),
        segments5=len(fifth),
        recut5=int(c4 != cf),
        recut_placebo=int(c4 != cp),
        new_segments=new,
        won_segments=wins,
        won_utts=int(wins > 0),
        edited=int(s["reason"] == "edit"),
    )
    words = {k: wer(t, lang) for k, t in hyp.items()}
    for name, transcript in zip(SYSTEMS, z["sources"], strict=True):
        words[name] = wer(transcript, lang)
    err = {k: editdistance.eval(ref, w) for k, w in words.items()}
    if ds == ALI:
        assert err["read_archive"] == control["errors"]["read"], (ds, uid)
    assert err["official"] == control["errors"]["hyp.guard6"] and len(ref) == control["units"]
    memo = {}
    comp = {}
    for k in ("four", "placebo", "fifth", "edited"):
        if words[k] not in memo:
            memo[words[k]] = trace(ref, words[k])[0]
        comp[k] = memo[words[k]]
        assert sum(comp[k]) == err[k]
    err["oracle4"] = seg_oracle(ref, four, lang)
    err["oracle5"] = seg_oracle(ref, fifth, lang)
    group = order(ds, uid)[0]
    if ds.startswith("LS-"):
        group = group.split("-")[0]
    targets = list(target_hits(ds, uid, ref, words))
    return dict(
        id=uid,
        dataset=ds,
        group=group,
        units=len(ref),
        errors=err,
        components=comp,
        flags=flags,
        reason=s["reason"],
        diag=s["diag"],
        targets=targets,
        changed={a + "-" + b: words[a] != words[b] for a, b in CONTRASTS},
        hyp={k: hyp[k] for k in METHODS if k != "raw"},
    )


def verify_and_eval(ds, *, partial=False):
    """Join immutable projections and audio results by UID, checking scores and digests."""
    meta = read(RUN / "base" / (ds + ".meta.json"))
    posts = available(ds, partial=partial)
    base_path = RUN / "base" / (ds + ".jsonl")
    assert sha(base_path) == meta["rows_sha"] and sha(base_path.with_suffix(".bin")) == meta["binary_sha"]
    assert sha(paired_path(ds)) == meta["output_sha"]
    z = rows(base_path)
    ref, ctrl = rows(corpus_dir(ds) / base_path.name), error_controls(ds)
    if ds == ALI:
        from audit_fifth_ali import evaluation

        fixed = SYSTEMS.index(evaluation()["base"]["fixed"])
        # This archive publishes aligned edit counts per utterance, no READ text.
        fixed_read = dict.fromkeys(ctrl)
    else:
        published = X / "fixed-base/results"
        config = read(published / (ds + ".json"))
        assert config["acoustic_scale"] == 0.95
        fixed = SYSTEMS.index(config["fixed"])
        pred = published / (ds + ".fixed.pred.jsonl")
        assert config["predictions_sha256"] == sha(pred)
        fixed_read = {u: r["hyp"]["read"] for u, r in rows(pred).items()}
    assert z.keys() == ref.keys() == ctrl.keys() == fixed_read.keys()
    raw = {}
    for path in sorted((RUN / "hyp").glob(ds + ".*.jsonl")):
        with path.open("rb") as fh:
            for line_bytes in fh:
                if partial and not line_bytes.endswith(b"\n"):
                    break
                r = json.loads(line_bytes)
                assert r["id"] in z and r["id"] not in raw
                raw[r["id"]] = r
    seen = set()
    out = REPORT / (ds + (".snapshot" if partial else "") + ".jsonl")
    with out.with_suffix(".part").open("w") as stream:
        for path in sorted((RUN / "score").glob(ds + ".*.jsonl")):
            with path.open("rb") as src:
                for buf in src:
                    if partial and not buf.endswith(b"\n"):
                        break
                    score = json.loads(buf)
                    uid = score["id"]
                    if partial and uid not in posts:
                        continue
                    assert uid not in seen
                    seen.add(uid)
                    assert score["row_hash"] == posts[uid]["row_hash"]
                    assert score["edited"] == posts[uid]["text"]
                    assert score["reason"] == posts[uid]["reason"]
                    result = evaluate_row(
                        ds, z[uid], score, raw[uid], ref[uid]["text"], ctrl[uid], fixed, fixed_read[uid]
                    )
                    stream.write(line(result))
                    if len(seen) % 5000 == 0:
                        print(ds, "evaluated", len(seen))
    assert seen and (partial or seen == ref.keys() == raw.keys() == posts.keys())
    out.with_suffix(".part").replace(out)
    return out


def summarize(path, *, check=True):
    names = (*SYSTEMS, *METHODS, "oracle4", "oracle5")
    groups = defaultdict(Counter)
    status, flags, errors, diag = (Counter() for _ in range(4))
    deltas = defaultdict(Counter)
    slices = defaultdict(Counter)
    types = defaultdict(Counter)
    targets = []
    n = units = 0
    drift = lng = 0.0
    with path.open() as fh:
        for rec in map(json.loads, fh):
            ds = rec["dataset"]
            n += 1
            units += rec["units"]
            e = rec["errors"]
            assert set(e) == set(names)
            status[rec["reason"]] += 1
            route = rec["reason"] if rec["reason"] in ("edit", "same") else "fallback"
            flags.update(rec["flags"])
            dg = rec["diag"]
            for k in ("fresh", "checked", "different", "recut"):
                diag[k] += int(dg[k])
            diag["reused"] += int(dg.get("reused", False))
            diag["different_error_count"] += int(e["official"] != e["four"])
            diag["replay_net_errors"] += e["four"] - e["official"]
            if route != "edit":
                assert rec["hyp"]["placebo"] == rec["hyp"]["fifth"]
            splits = [route, "four_correct" if e["four"] == 0 else "four_incorrect"]
            if not wer(rec["hyp"]["official"], language(ds)):
                assert rec["hyp"]["edited"] == rec["hyp"]["official"]
                splits.append("blank_input")
            if rec["targets"]:
                splits.append("target_sentences")
            if rec["changed"]["placebo-fifth"]:
                assert route == "edit"
                splits.append(
                    "changed_with_new_segment" if rec["flags"]["won_utts"] else "changed_without_new_segment"
                )
            for label in splits:
                slices[label].update(n=1, units=rec["units"], **e)
            drift = max(drift, dg["delta"])
            lng = max(lng, dg["lm_delta"])
            errors.update(e)
            for k, c in rec["components"].items():
                types[k].update(dict(zip(("S", "D", "I"), c, strict=True)))
            group = groups[rec["group"]]
            group["units"] += rec["units"]
            group.update(e)
            targets.extend(rec["targets"])
            for a, b in CONTRASTS:
                diff = e[b] - e[a]
                key = a + "-" + b
                deltas[key].update(
                    better=int(diff < 0),
                    worse=int(diff > 0),
                    changed=int(rec["changed"][key]),
                    saved=max(-diff, 0),
                    added=max(diff, 0),
                )
    if check:
        counts = read(RUN / "base" / (ds + ".meta.json"))["counts"]
        if ds == ALI:
            from audit_fifth_ali import published_errors

            published = published_errors()
        else:
            published = read(BASE / "summary" / (ds + ".json"))["errors"]
        assert all(errors[k] == published[k] for k in SYSTEMS)
        assert errors["read_archive"] == published["br"]
        assert (n, units, errors["official"]) == (counts["utts"], counts["units"], counts["errors"])
    assert sum(status.values()) == n
    assert sum(slices[k]["n"] for k in ("edit", "same", "fallback")) == n
    effect = errors["fifth"] - errors["placebo"]
    assert effect == slices["edit"]["fifth"] - slices["edit"]["placebo"]
    kinds = ("changed_with_new_segment", "changed_without_new_segment")
    assert sum(slices[k]["n"] for k in kinds) == deltas["placebo-fifth"]["changed"]
    assert sum(slices[k]["fifth"] - slices[k]["placebo"] for k in kinds) == effect
    return dict(
        dataset=ds,
        n=n,
        units=units,
        groups=len(groups),
        errors=dict(errors),
        components=dict(types),
        format=dict(status),
        slices=dict(slices),
        flags=dict(flags),
        diagnostics=dict(diag),
        max_acoustic_delta=drift,
        max_lm_delta=lng,
        contrasts=dict(deltas),
        targets=targets,
    ), groups


def intervals(strata, contrasts=CONTRASTS):
    """Resample groups jointly across systems, independently by dataset, in bounded batches."""
    rng = np.random.default_rng(42012)
    draws = np.zeros((8192, len(contrasts) + 1), dtype=np.int64)
    for groups in strata:
        values = np.array(
            [[v["units"]] + [v[b] - v[a] for a, b in contrasts] for g, v in sorted(groups.items())],
            dtype=np.int64,
        )
        for j in range(0, len(draws), 64):
            ids = rng.integers(0, len(groups), size=(64, len(groups)))
            draws[j : j + 64] += values[ids].sum(axis=1)
    low, high = np.quantile(100 * draws[:, 1:] / draws[:, :1], [0.025, 0.975], axis=0)
    return {a + "-" + b: [float(lo), float(hi)] for (a, b), lo, hi in zip(contrasts, low, high, strict=True)}


def combine(name, reports, groups, bootstrap):
    count = sum(r["n"] for r in reports)
    units = sum(r["units"] for r in reports)
    errors = {k: sum(r["errors"][k] for r in reports) for k in reports[0]["errors"]}
    delta = {}
    for a, b in CONTRASTS:
        key = a + "-" + b
        agg = Counter()
        for r in reports:
            agg.update(r["contrasts"][key])
        assert agg["added"] - agg["saved"] == errors[b] - errors[a]
        delta[key] = dict(agg, errors=errors[b] - errors[a], pp=100 * (errors[b] - errors[a]) / units)
    ci = intervals(groups) if bootstrap else {}
    return dict(
        dataset=name,
        n=count,
        units=units,
        errors=errors,
        contrasts=delta,
        ci=ci,
        rates={k: 100 * v / units for k, v in errors.items()},
    )


def report(datasets, refresh, partial):
    REPORT.mkdir(exist_ok=True, parents=True)
    summary, strata = {}, {}
    for ds in datasets:
        if refresh:
            path = verify_and_eval(ds, partial=partial)
        else:
            path = REPORT / (ds + (".snapshot" if partial else "") + ".jsonl")
        summary[ds], strata[ds] = summarize(path, check=not partial)
        s = summary[ds]
        print(ds, s["n"], s["units"], s["errors"], s["format"], s["diagnostics"], s["flags"])
        print(
            "targets",
            len(s["targets"]),
            {k: sum(t["hits"][k] for t in s["targets"]) for k in ("four", "edited", "placebo", "fifth")},
        )
    if partial:
        return
    comparisons = {}
    for key, names in [(d, [d]) for d in datasets] + [
        ("LibriSpeech", ["LS-clean", "LS-other"]),
        ("English", [d for d in TESTS if d not in MIX]),
        ("Mixed", [d for d in MIX if d != ALI]),
    ]:
        if not set(names).issubset(summary):
            continue
        comparisons[key] = combine(key, [summary[d] for d in names], [strata[d] for d in names], True)
        print(
            key,
            "fifth vs four",
            comparisons[key]["contrasts"]["four-fifth"],
            comparisons[key]["ci"]["four-fifth"],
        )
    tag = "all" if set(datasets) == set(TESTS) else "_".join(datasets)
    save(REPORT / (tag + ".json"), dict(prompt=FORMAT, splits=summary, combined=comparisons))
    cols = [
        "dataset",
        "utterances",
        "units",
        *comparisons[datasets[0]]["rates"],
        "delta_errors",
        "delta_pp",
        "ci_low",
        "ci_high",
        "saved",
        "added",
        "better",
        "worse",
    ]
    data = []
    for ds, x in comparisons.items():
        c = x["contrasts"]["four-fifth"]
        data.append(
            [
                ds,
                x["n"],
                x["units"],
                *[round(v, 6) for v in x["rates"].values()],
                c["errors"],
                round(c["pp"], 6),
                *[round(n, 6) for n in x["ci"]["four-fifth"]],
                c["saved"],
                c["added"],
                c["better"],
                c["worse"],
            ]
        )
    write_csv(REPORT / (tag + ".csv"), cols, data)
    targets = [t for s in summary.values() for t in s["targets"]]
    keys = [*SYSTEMS, "official", "four", "edited", "placebo", "fifth", "freeze4"]
    cols = ["dataset", "id", "target", "other_sense", "any4", *keys] + [k + "_aligned" for k in keys]
    data = [
        [
            t["dataset"],
            t["id"],
            t["target"],
            t["other_sense"],
            t["any4"],
            *[t["hits"][k] for k in keys],
            *[t["forms"][k] for k in keys],
        ]
        for t in targets
    ]
    write_csv(REPORT / (tag + "-targets.csv"), cols, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=TESTS)
    parser.add_argument("--reuse", action="store_true", help="Report previously verified evaluations")
    parser.add_argument("--snapshot", action="store_true", help="Debug incomplete runs. No final summary")
    args = parser.parse_args()
    assert len(set(args.datasets)) == len(args.datasets)
    report(args.datasets, not args.reuse, args.snapshot)
