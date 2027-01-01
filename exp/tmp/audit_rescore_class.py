# Compare nested score families by dev-only edit risk, using sparse changes of the full-sentence loss.
# dataset     constant  utterance  segment  length
# LS-clean    814       809        811      818
# LS-other    1648      1640       1643     1660
# ASRU-test   14636     14490      14488    14636
# TALCS-test  30189     30390      30317    30189
from math import log1p, exp
from pathlib import Path
import sys
import numpy as np
from exp.tmp.audit_rescore_data import (
    ALL,
    OUT,
    lang,
    FIXED,
    load,
    save,
    scorer,
    read_rows,
)
from exp.tmp.audit_rescore_geo import sweeps, paths

DOMAIN = {
    "LS-clean": "LS-dev-clean",
    "LS-other": "LS-dev-other",
    "ASRU-test": "ASRU-dev",
    "TALCS-test": "TALCS-dev",
}
ORIG = {"en": ["LS-dev-clean"], "zh-en": ["ASRU-dev", "TALCS-dev"]}
POOLED = {"en": ["LS-dev-clean", "LS-dev-other"], "zh-en": ORIG["zh-en"]}
EPS = [a * d for a in (0.125, 0.25, 0.5, 1) for d in (-1, 1)]
ARGS = (
    [("constant", 0)]
    + [(kind, t) for kind in ["utterance", "segment"] for t in EPS]
    + [("length", t) for t in EPS + [-2, 2, -4, 4, -8, 8]]
)
FAMILIES = ["constant", "utterance", "segment", "length"]


def grid(ds):
    return np.array(load(f"grid-{lang(ds)}.json"))[:, 0]


def factors(row):
    r = [max(v) - min(v) for v in row["r"]]
    p = [max(v) - min(v) for v in row["l"]]
    j = max(1, len(r))
    return {
        "utterance": [log1p(sum(r) / j) - log1p(sum(p) / j)] * len(r),
        "segment": [log1p(a) - log1p(b) for a, b in zip(r, p, strict=True)],
    }


def decision(row, arg):
    name, t, alpha = arg
    z = factors(row)[name] if name in ("utterance", "segment") else [0] * len(row["r"])
    bonus = t if name == "length" else 0.0

    def choose(r, prior, n, feature):
        w = alpha * exp(t * feature)

        def cost(j):
            v = r[j] - bonus * n[j]
            return v + w * prior[j], v, j

        return min(range(len(r)), key=cost)

    return tuple(choose(*a) for a in zip(row["r"], row["l"], row["n"], z, strict=True))


def build(ds):
    values = grid(ds)
    first = []
    changes = []
    rng = np.random.default_rng(94)
    ncheck = 0
    for i, row in enumerate(read_rows(ds)):
        score = scorer(row)
        start, events = sweeps(row)
        z = factors(row)
        base = []
        for h, (method, t) in enumerate(ARGS):
            if method == "length":
                a, b = sweeps(row, t)
            else:
                a = start
                b = (
                    events
                    if h == 0
                    else [(u / exp(t * z[method][j]), j, k) for u, j, k in events]
                )
            choices = list(paths(a, b, score))
            base.append(choices[0][2])
            for (u, _, err), (_, _, prev) in zip(choices[1:], choices):
                if err != prev:
                    changes.append((i, h, u, err - prev))
            if rng.random() < 0.006:
                lam = float(rng.choice(values))
                path = max(
                    (v for v in choices if v[0] < lam), key=lambda item: item[0]
                )[1]
                assert decision(row, (method, t, lam)) == path
                ncheck += 1
        first.append(base)
        score.cache_clear()
    i, h, u, d = map(np.array, zip(*changes))
    j = np.searchsorted(values, u, side="right")
    keep = j < len(values)
    np.savez_compressed(
        OUT / f"events-{ds}.npz",
        first=np.asarray(first, dtype=np.int32),
        owner=i[keep],
        kind=h[keep],
        at=j[keep],
        delta=d[keep],
    )
    data = Risk(ds)
    old = data.geo["bayes"]
    assert np.array_equal(old, data.errors(("constant", 0, FIXED[lang(ds)])))
    if ds not in DOMAIN:
        from exp.table2_kl_aligned import paths as file_paths
        import json

        p = file_paths(Path(sys.argv[1]), ds, True)[3] / f"devgrid.{ds}.hyp.json"
        assert np.array_equal(json.loads(p.read_text())["errors"][0], data.surface[0])
    print(ds, len(i), ncheck, "original errors", int(old.sum()), flush=True)


class Risk:
    def __init__(self, ds):
        self.ds = ds
        self.grid = grid(ds)
        self.geo = dict(np.load(OUT / f"geometry-{ds}.npz"))
        z = dict(np.load(OUT / f"events-{ds}.npz"))
        self.first = z["first"]
        self.owner = z["owner"]
        self.at = z["at"]
        self.kind = z["kind"]
        self.delta = z["delta"]
        self.shape = (len(ARGS), len(self.grid))
        self.idx = self.kind * len(self.grid) + self.at
        self.units = self.geo["units"]
        self.g = self.geo["g"]
        self.surface = self.aggregate()

    def aggregate(self, weights=None):
        start = self.first.sum(0) if weights is None else weights @ self.first
        w = self.delta if weights is None else self.delta * weights[self.owner]
        jumps = np.bincount(self.idx, weights=w, minlength=np.prod(self.shape)).reshape(
            self.shape
        )
        return start[:, None] + jumps.cumsum(1).astype(np.int64)

    def errors(self, arg):
        m, t, lam = arg
        pos = ARGS.index((m, t))
        j = np.searchsorted(self.grid, lam)
        assert self.grid[j] == lam
        k = (self.kind == pos) & (self.at <= j)
        return self.first[:, pos] + np.bincount(
            self.owner[k], weights=self.delta[k], minlength=len(self.units)
        ).astype(int)


def eligible(method):
    return [i for i, (m, t) in enumerate(ARGS) if i == 0 or m == method]


def winner(cost, g, method):
    ix = eligible(method)
    row, col = divmod(int(cost[ix].argmin()), len(g))
    return (*ARGS[ix[row]], float(g[col]))


def train(dsets, method):
    cost = sum(d.surface for d in dsets)
    g = dsets[0].grid
    assert all(np.array_equal(d.grid, g) for d in dsets)
    arg = winner(cost, g, method)
    return arg, int(cost[eligible(method)].min())


def select():
    datasets = {n: Risk(n) for n in DOMAIN.values()}
    result = {}
    for test, dev in DOMAIN.items():
        design = {
            "original": ORIG[lang(test)],
            "pool": POOLED[lang(test)],
            "domain": [dev],
        }
        result[test] = {
            label: {k: train([datasets[n] for n in names], k) for k in FAMILIES}
            for label, names in design.items()
        }
        assert result[test]["original"]["constant"][0][2] == FIXED[lang(test)]
    save("dev-choice.json", result)
    return result


if __name__ == "__main__":
    for ds in sys.argv[2:] or ALL:
        build(ds)
    if not sys.argv[2:]:
        select()
