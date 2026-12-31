# 实验目的：逐项重放五路覆盖、固定分数和统一权重的效果，用词项留出检查调权敏感度。
# Paths | utterances | distinct terms | occurrences | reference words
#     5 |         24 |             13 |          25 |             643
"""No generation or rescoring here. Never use the term labels to edit or select any one output."""

import argparse
from collections import Counter
import json
from audit_live24_eval import (
    LIVE,
    SYSTEM,
    PARAMS,
    assess,
    base_systems,
    branches,
    choose,
    costs,
    data,
    join,
    metric,
    references,
    table,
    trace,
)
from audit_fifth_report import seg_oracle
from audit_live24_lambda import frontier

GRID = (0.0, 0.25, 0.5, 0.63, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 16)


def predict(corpus, base, weight, prior=None, acoustic=None, **flags):
    return {
        uid: choose(
            row,
            base[row["ds"]],
            scale=weight / PARAMS[0],
            prior=prior[uid] if prior else None,
            acoustic=acoustic[uid] if acoustic else None,
            **flags,
        )
        for uid, row in corpus.items()
    }


def grid(corpus, base, prior, refs):
    report = []
    held = []
    details = {}
    for weight in GRID:
        paths = predict(corpus, base, weight, prior)
        report.append(dict(weight=weight, **metric(paths, refs)))
        details[weight] = []
        for meta, ref, pos in refs:
            er, result = assess(paths[meta["id"]]["text"], ref, pos)
            details[weight].append(([(t, v[0]) for (_, t), v in zip(pos, result, strict=True)], er))
    groups = sorted({term for _, _, pos in refs for _, term in pos})
    assert len(groups) == 13
    for term in groups:
        # Exclude the entire utterance of a held-out term, including co-occurring terms.
        def training(weight):
            hits = errs = 0
            for tests, err in details[weight]:
                if all(t != term for t, h in tests):
                    hits += sum(h for t, h in tests)
                    errs += err
            return -hits, errs, weight

        weight = min(GRID, key=training)
        matches = [h for tests, err in details[weight] for t, h in tests if t == term]
        held.append(dict(term=" ".join(term), weight=weight, hits=sum(matches), count=len(matches)))
    assert sum(x["count"] for x in held) == 25
    return report, held


def ablate(paths, refs):
    hit = coverage = total = errors = perfect = minimum = 0
    for s, ref, pos in refs:
        r = paths[s["id"]]
        tracks = [join(z["texts"][i] for z in r["four"]) for i in range(4)]
        before = [assess(t, ref, pos)[1] for t in tracks]
        er, res = assess(r["edited"], ref, pos)
        errors += er
        perfect += int(er == 0)
        hit += sum(x[0] for x in res)
        minimum += seg_oracle(ref, r["fifth"] or r["placebo"], "en")
        total += len(pos)
        coverage += sum(max(v[0] for v in part) for part in zip(*before, res, strict=True))
    assert total == 25
    return dict(
        extra_hit=hit, coverage=coverage, extra_errors=errors, extra_perfect=perfect, min_errors=minimum
    )


def describe(root, b, refs, sources):
    summary = []
    initial = None
    for key in sources:
        corpus = data(key)
        paired = {u: (r["four"], r["placebo"]) for u, r in corpus.items()}
        if initial is None:
            initial = paired
        else:
            assert all(initial[u][0] == pair[0] for u, pair in paired.items())
            assert all(initial[u][1] == pair[1] for u, pair in paired.items())
        base = metric(predict(corpus, b, 0.63, four=True), refs)
        method = dict(source=key, **ablate(corpus, refs), **metric(predict(corpus, b, 0.63), refs))
        assert (base["hits"], base["errors"]) == (5, 32)
        summary.append(method)
    table(root / "streams.csv", summary)
    print("streams", [(r["source"], r["extra_hit"], r["coverage"], r["hits"], r["errors"]) for r in summary])


def freeze(root, corpus, base, prior, refs, weight):
    """Write all five aligned costs. References and labels only appear in the evaluation files."""
    chosen = predict(corpus, base, weight, prior)
    orig = predict(corpus, base, 0.63)
    four = predict(corpus, base, 0.63, four=True)
    compare = trace(corpus, orig, refs, base)[0]
    diagnostic = []
    utterances = []
    matrix = []
    for s, ref, pos in refs:
        uid = s["id"]
        row = corpus[uid]
        seq = row["fifth"] or row["placebo"]
        number = int(s["number"])
        tracks = [join(segment["texts"][j] for segment in row["four"]) for j in range(4)]
        tracks.append(row["edited"])
        combined = dict(zip(SYSTEM, tracks, strict=True))
        combined.update(four=four[uid]["text"], original=orig[uid]["text"], shared=chosen[uid]["text"])
        statuses = {k: assess(v, ref, pos) for k, v in combined.items()}
        utterances.append(
            dict(
                number=number,
                id=uid,
                current=s["current"],
                **combined,
                reference=s["reference"],
                **{k + "_errors": v[0] for k, v in statuses.items()},
            )
        )
        for t, (index, term) in enumerate(pos):
            entry = dict(number=number, target=" ".join(term))
            for name, (_, values) in statuses.items():
                hit, form = values[t]
                entry[name] = form
                entry[name + "_hit"] = hit
            entry["coverage"] = max(entry[name + "_hit"] for name in SYSTEM)
            matrix.append(entry)
        segments = []
        for i, part in enumerate(seq):
            reads = part["reads"]
            texts = part["texts"]
            nll = prior[uid][i]
            original = part["losses"]
            # Separate the fixed guard6 adjustment from NLL. The weight scales both.
            length = [x / PARAMS[0] for x in costs(texts, [0.0] * 5, [0.0] * 5, "en")]
            before = orig[uid]["indices"][i]
            after = chosen[uid]["indices"][i]

            def cost(w, lm):
                return [r + w * (c + v) for r, c, v in zip(reads, lm, length, strict=True)]

            assert min(range(5), key=lambda j: (cost(weight, nll)[j], reads[j], texts[j])) == after
            assert min(range(5), key=lambda j: (cost(0.63, original)[j], reads[j], texts[j])) == before
            segments.append(dict(texts=texts, reads=reads, original=original, common=nll, length=length))
            for j, system in enumerate(SYSTEM):
                diagnostic.append(
                    dict(
                        number=number,
                        segment=i,
                        system=system,
                        text=texts[j],
                        read=reads[j],
                        lm=original[j],
                        adjustment=length[j],
                        original=cost(0.63, original)[j],
                        original_win=int(before == j),
                        common_lm=nll[j],
                        shared=cost(weight, nll)[j],
                        shared_win=int(after == j),
                    )
                )
        yield dict(number=number, segments=segments)
    table(root / "positions.csv", matrix)
    table(root / "segments.csv", diagnostic)
    table(root / "sentences.csv", utterances)
    table(root / "old-gaps.csv", compare)
    public = [{k: v for k, v in item.items() if k not in {"id", "offered", "selected"}} for item in compare]
    for row, match in zip(public, matrix, strict=True):
        assert row["term"] == match["target"] and row["number"] == match["number"]
        assert row["hit"] == match["original_hit"]
        row.update(final=match["shared_hit"], selected=match["shared"])
    for row, source in zip(public, compare, strict=True):
        row.update(shared_lm_063="", shared_net_063="", shared_net_final="", new_winner="")
        if row["hit"] or row["segment"] == "":
            continue
        uid = source["id"]
        r = corpus[uid]
        seq = r["fifth"] or r["placebo"]
        i = row["segment"]
        seg = seq[i]
        a = SYSTEM.index(row["system"])
        b = SYSTEM.index(row["winner"])
        losses = prior[uid][i]
        values = costs(seg["texts"], seg["reads"], losses, "en")
        weighted = PARAMS[0] * (losses[a] - losses[b])
        net = values[a] - values[b]
        assert abs(net - row["read"] - weighted - row["length"]) < 1.0e-6
        row.update(
            shared_lm_063=weighted,
            shared_net_063=net,
            shared_net_final=row["read"] + weight * (net - row["read"]) / PARAMS[0],
            new_winner=SYSTEM[chosen[uid]["indices"][i]],
        )
    for row in public:
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 6)
    table(root / "public-gaps.csv", public)
    print("errors", sum(not r["hit"] for r in compare), Counter(x["side"] for x in compare))


def report(args):
    root = LIVE / args.dest
    root.mkdir(exist_ok=True)
    corpus = data(args.key)
    base = base_systems()
    prior = branches([args.large])[args.large + "." + args.context]
    refs = list(references())
    assert sum(len(r) for _, r, _ in refs) == 643
    describe(root, base, refs, args.streams or [args.key])
    rs, held = grid(corpus, base, prior, refs)
    table(root / "grid.csv", rs)
    table(root / "held.csv", held)
    print("held", sum(r["hits"] for r in held), Counter(r["weight"] for r in held))
    print("grid", [(r["weight"], r["hits"], r["errors"]) for r in rs])
    scale = json.loads((LIVE / "units.json").read_bytes())["equivalent_weight"]
    print("acoustic frames per word adjustment", scale, metric(predict(corpus, base, scale, prior), refs))
    print("original", frontier(corpus, None, None, refs))
    print("shared", frontier(corpus, None, prior, refs))
    frozen = list(freeze(root, corpus, base, prior, refs, args.weight))
    (root / "settings.json").write_text(
        json.dumps(dict(original=0.63, common=args.weight, context=args.context))
    )
    (root / "five.json").write_text(json.dumps(frozen, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("key")
    p.add_argument("large")
    p.add_argument("--streams", nargs="+")
    p.add_argument("--context", default="related")
    p.add_argument("--weight", type=float, default=5.0)
    report(p.parse_args())
