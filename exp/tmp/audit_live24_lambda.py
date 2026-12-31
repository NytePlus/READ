# 实验目的：枚举统一非负 LM 权重下的分段排序临界值，给出固定两列代价可达的开发集上界。
# Inputs | paths | reference words | bias per path
#     24 |     5 |             643 | none
"""Diagnostic only. No weight is fitted or used by the deployed decoder."""

import argparse
import numpy as np
from audit_live24_eval import LIVE, STANDARD, PARAMS, data, costs, join, branches, table, references, assess


def frontier(data_, a, priors, refs):
    segments = []
    spans = {}
    for uid, rec in data_.items():
        seq = rec["fifth"] or rec["placebo"]
        start = len(segments)
        for i, s in enumerate(seq):
            reads = s["reads"] if a is None else a[uid][i]
            losses = s["losses"] if priors is None else priors[uid][i]
            names = s["texts"]
            lm = np.array(costs(names, [0.0] * 5, losses, "en")) / PARAMS[0]
            order = sorted(range(5), key=lambda k: (reads[k], names[k]))
            segments.append(([reads[k] for k in order], lm[order], [names[k] for k in order]))
        spans[uid] = (start, len(segments))
    A = np.array([s[0] for s in segments])
    L = np.array([s[1] for s in segments])
    diff = A[:, :, None] - A[:, None, :]
    den = L[:, None, :] - L[:, :, None]
    x = np.divide(diff, den, out=np.zeros_like(den), where=den != 0)
    edges = sorted({0.0, *x[(x > 0) & np.isfinite(x)].tolist()})
    limits = edges + [max(edges) * 2 + 1]
    coeffs = sorted(
        set(
            edges
            + [(i + j) / 2 for i, j in zip(limits, limits[1:])]
            + [0.63, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0]
        )
    )
    winners = np.argmin(A[None] + np.array(coeffs)[:, None, None] * L[None], axis=2)
    items = []
    hist = {}
    for weight, path in zip(coeffs, winners, strict=True):
        good = bad = 0
        missing = []
        for s, ref, pos in refs:
            uid = s["id"]
            left, end = spans[uid]
            key = (uid, tuple(path[left:end]))
            if key not in hist:
                text = join(segments[i][2][path[i]] for i in range(left, end))
                hist[key] = assess(text, ref, pos)
            er, st = hist[key]
            good += sum(b for b, t in st)
            bad += er
            missing.extend(s["number"] for b, t in st if not b)
        items.append((good, bad, float(weight), " ".join(missing)))
    best = max(x[0] for x in items)
    top = min((x for x in items if x[0] == best), key=lambda x: (x[1], abs(x[2] - 0.63)))
    orig = next(x for x in items if x[2] == 0.63)
    return dict(
        hits=best,
        errors=top[1],
        weight=top[2],
        miss=top[3],
        initial=orig[0],
        initial_errors=orig[1],
        first=min(x[2] for x in items if x[0] == best),
        last=max(x[2] for x in items if x[0] == best),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("prior", nargs="*")
    p.add_argument("--input", default=STANDARD)
    p.add_argument("--acoustic", nargs="*", default=[])
    args = p.parse_args()
    corpus = data(args.input)
    refs = list(references())
    aa = {"baseline": None, **branches(args.acoustic)}
    ll = {"baseline": None, **branches(args.prior)}
    stats = []
    for b, losses in ll.items():
        for k, a in aa.items():
            if k.endswith(".repeated"):
                continue
            r = frontier(corpus, a, losses, refs)
            stats.append(dict(read=k, lm=b, **r))
            if r["hits"] >= 23 or b == "baseline" and k == "baseline":
                print(k, b, r["hits"], r["errors"], round(r["weight"], 3), r["miss"], flush=True)
    table(LIVE / (args.dest + ".csv"), sorted(stats, key=lambda r: (-r["hits"], r["errors"])))
