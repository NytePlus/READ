# Partition corpus edit loss by nested action classes, using every positive linear-score crossing.
# dataset     B      global  sentence  segment  Pareto  unrestricted
# LS-clean    814    806     597       592      591     415
# LS-other    1648   1607    1195      1161     1148    849
# ASRU-test   14636  14413   11038     10868    10296   8654
# TALCS-test  30189  30083   25899     25335    24651   22381
from collections import defaultdict
from itertools import product, groupby
from math import prod, inf
import sys
import numpy as np
from numba import njit
from exp.tmp.audit_rescore_data import (
    OUT,
    ALL,
    read_rows,
    scorer,
    save,
    group,
    lang,
    FIXED,
    load,
)


def envelope(r, prior):
    # At a crossing prefer smaller intercept, then smaller candidate index.
    i = min(range(len(r)), key=lambda j: (r[j], j))
    first = i
    switches = []
    while True:
        options = [
            ((r[j] - r[i]) / (prior[i] - prior[j]), prior[j], j)
            for j in range(len(r))
            if prior[j] < prior[i]
        ]
        if not options:
            return first, switches
        u, _, i = min(options)
        assert u >= 0 and (not switches or u > switches[-1][0])
        switches.append((u, i))


def add_length_possible(r, prior, n, i):
    # Fourier-Motzkin elimination of the signed unit bonus b from R + a*L - b*n.
    # At equal cost, smaller sorted index wins. Keep strict inequalities for earlier competitors.
    same = []
    lower = []
    upper = []
    for j in range(len(r)):
        if i == j:
            continue
        a, b, h = r[i] - r[j], prior[i] - prior[j], n[i] - n[j]
        if h == 0:
            same.append((a, b, j < i))
        elif h > 0:
            lower.append((a, b, h, j < i))
        else:
            upper.append((a, b, -h, j < i))
    same.extend(
        (p * k + u * h, q * k + v * h, s or z)
        for p, q, h, s in lower
        for u, v, k, z in upper
    )
    lo, hi = 0.0, inf
    for a, b, strict in same:
        if b > 0:
            hi = min(hi, -a / b)
        if b < 0:
            lo = max(lo, -a / b)
        if b == 0 and (a > 0 or (a == 0 and strict)):
            return False
    if lo != hi:
        return lo < hi
    return all((a + b * lo < 0 if strict else a + b * lo <= 0) for a, b, strict in same)


def geometry(r, prior, n):
    start, sw = envelope(r, prior)
    full = tuple(range(len(r)))
    supported = {start, *[i for _, i in sw]}
    pareto = {
        i
        for i in full
        if not any(
            r[j] <= r[i]
            and prior[j] <= prior[i]
            and (r[j] < r[i] or prior[j] < prior[i])
            for j in full
        )
    }
    extra = {i for i in full if add_length_possible(r, prior, n, i)}
    assert supported <= extra
    return (
        start,
        sw,
        tuple(sorted(supported)),
        tuple(sorted(supported | pareto)),
        tuple(sorted(extra)),
        full,
    )


def sweeps(row, b=0.0):
    start = []
    changes = []
    for j, (r, prior, n) in enumerate(zip(row["r"], row["l"], row["n"], strict=True)):
        i, sw = envelope([v - b * t for v, t in zip(r, n, strict=True)], prior)
        start.append(i)
        changes.extend((u, j, v) for u, v in sw)
    return start, changes


def paths(start, events, score):
    p = list(start)
    yield -inf, tuple(p), score(tuple(p))[0]
    for k, grouped in groupby(sorted(events), key=lambda v: v[0]):
        for _, j, i in grouped:
            p[j] = i
        yield k, tuple(p), score(tuple(p))[0]


def direct(row, a, b=0.0):
    return tuple(
        min(range(len(r)), key=lambda j: r[j] - b * n[j] + a * prior[j])
        for r, prior, n in zip(row["r"], row["l"], row["n"], strict=True)
    )


@njit(cache=True)
def lattice(ref, tokens, ends, bounds, included):
    # Edit distance to the union of all paths, with DP state indexed by reference prefix.
    h = np.arange(len(ref) + 1)
    for j in range(len(bounds) - 1):
        out = np.full(len(ref) + 1, 10**8)
        for i in range(bounds[j], bounds[j + 1]):
            if not included[i]:
                continue
            old = h.copy()
            for p in range(ends[i], ends[i + 1]):
                left = old[0] + 1
                diag = old[0]
                old[0] = left
                for k in range(1, len(old)):
                    z = min(diag + (tokens[p] != ref[k - 1]), 1 + min(old[k], left))
                    left = z
                    diag = old[k]
                    old[k] = z
            out = np.minimum(out, old)
        h = out
    return h[-1]


def optimizer(row, score):
    if row["en"]:
        return lambda sets: min(score(p)[0] for p in product(*sets))
    vocab = {}

    def tok(t):
        return vocab.setdefault(t, len(vocab))

    ref = np.array([tok(t) for t in row["ref"]], dtype=np.int64)
    blocks = row["blocks"]
    tokens = np.array(
        [tok(t) for bl in blocks for words in bl for t in words], dtype=np.int64
    )
    ends = np.cumsum([0] + [len(words) for bl in blocks for words in bl])
    bounds = np.cumsum([0] + list(map(len, blocks)))

    def compute(sets):
        keep = np.ones(len(ends) - 1, dtype=np.bool_)
        for j, ix in zip(row["idx"], sets, strict=True):
            keep[bounds[j] : bounds[j + 1]] = False
            for k in ix:
                keep[bounds[j] + k] = True
        return lattice(ref, tokens, ends, bounds, keep)

    return compute


def analyze(ds):
    y = lang(ds)
    rows = defaultdict(list)
    lam = FIXED[y]
    grid = np.array(load(f"grid-{y}.json"))[:, 0]
    rng = np.random.default_rng(64)
    total = crit = verified = 0
    for row in read_rows(ds):
        score = scorer(row)
        truth = row["ref"]
        geo = [
            geometry(*triple)
            for triple in zip(row["r"], row["l"], row["n"], strict=True)
        ]
        start, events = sweeps(row)
        intervals = list(paths(start, events, score))
        cuts = [v[0] for v in intervals]
        e = [v[2] for v in intervals]
        best = score(tuple(row["base"]))[0]
        assert direct(row, lam) == tuple(row["base"])
        assert (
            e[np.searchsorted(cuts, lam, side="left") - 1] == best == row["frozen"][1]
        )
        assert e[0] == row["frozen"][2]
        # Preserve the actual whole-utterance error where metrics are non-additive.
        four = min(score(tuple(p))[0] for p in row["paths4"])
        assert min(four, best) == row["frozen"][0]
        supported, pareto, length, unrestricted = [
            tuple(g[i] for g in geo) for i in range(2, 6)
        ]
        choices = prod(map(len, unrestricted))
        total += choices
        # Enumerate all English sentences. Cross-check the mixed-language DP on a stratified sample.
        true_opt = optimizer(row, score)
        cache = {tuple(): best} if not geo else {}
        for opts in [unrestricted, pareto, supported, length]:
            if opts not in cache:
                cache[opts] = true_opt(opts)
        if not row["en"] and choices <= 512 and rng.random() < 0.04:
            for opts, v in cache.items():
                assert min(score(p)[0] for p in product(*opts)) == v
            verified += 1
        for i, (u, path, err) in enumerate(intervals):
            high = cuts[i + 1] if i + 1 < len(cuts) else inf
            x = (
                0
                if i == 0
                else (u + high) / 2
                if np.isfinite(high)
                else max(1.0, 2 * u + 1)
            )
            assert direct(row, x) == path
            crit += 1
        assert (
            cache[unrestricted] <= cache[pareto] <= cache[supported] <= min(e) <= best
        )
        assert cache[unrestricted] <= cache[length] <= cache[supported]
        assert cache[unrestricted] <= four
        info = dict(
            units=len(truth),
            g=group(ds, row["uid"]),
            read=e[0],
            bayes=best,
            four=four,
            short=min(four, best),
            sentence=min(e),
            segment=cache[supported],
            pareto=cache[pareto],
            full=cache[unrestricted],
            length=cache[length],
            nseg=len(geo),
            actions=choices,
            achanges=len(events),
            thresholds=cuts[1:],
            jumps=np.diff(e).tolist(),
            nupper=sum(len(g[-1]) - len(g[2]) for g in geo),
        )
        for k, v in info.items():
            rows[k].append(v)
        score.cache_clear()
    offsets = np.cumsum([0] + list(map(len, rows["jumps"])))
    out = {k: np.array(v) for k, v in rows.items() if k not in ["jumps", "thresholds"]}
    out.update(
        starts=offsets,
        thresholds=np.concatenate(rows["thresholds"]),
        jumps=np.concatenate(rows["jumps"]).astype(int),
    )
    np.savez_compressed(OUT / f"geometry-{ds}.npz", **out)
    summary = {
        k: int(sum(rows[k]))
        for k in [
            "units",
            "read",
            "bayes",
            "four",
            "short",
            "sentence",
            "segment",
            "pareto",
            "full",
            "length",
            "actions",
            "achanges",
            "nupper",
        ]
    }
    summary.update(verified=verified, regions=crit)
    save(f"geo-{ds}.json", summary)
    print(ds, summary, flush=True)
    assert np.isclose(grid[0], 0)


if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        analyze(name)
