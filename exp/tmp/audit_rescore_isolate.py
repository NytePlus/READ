# Exclude both repeated ID fields and rebuild a four-path control independent of the old Bayes shortlist entry.
# TALCS-test       base   shared  domain  Omni_domain
# fixed_shortlist  30189  30189   27990   27598
# four_only        30070  30712   28431   27767
from functools import lru_cache
import numpy as np
from exp.tmp.audit_rescore_class import Risk, winner
from exp.tmp.audit_rescore_data import OUT, read_rows, save
from exp.tmp.audit_rescore_transfer import data, beta, curve, GRID, name, MIX, TARGET
from exp.tmp.audit_rescore_eval import intervals


@lru_cache(None)
def records(ds):
    z = data(ds)
    ids = []
    r = np.zeros((len(z["g"]), 4))
    prior = r.copy()
    for i, row in enumerate(read_rows(ds)):
        ids.append(row["uid"].split("_"))
        for j, p in enumerate(row["paths4"]):
            for k, a in enumerate(p):
                r[i, j] += row["r"][k][a]
                prior[i, j] += row["l"][k][a]
    return ids, r, prior


def four(ds, lam):
    z = data(ds)
    _, r, prior = records(ds)
    cost = np.full_like(z["pref"], np.inf)
    i = np.arange(len(cost))
    np.minimum.at(cost, (i[:, None], z["source"]), r + lam * prior)
    # Canonical text order for every tie. The old Bayes choice carries no priority.
    cols = z["lexical"]
    left = np.isfinite(cost)
    assert left.any(1).all()
    assert np.isfinite(z["pref"])[left].all()
    e = np.where(left, z["errors"], np.inf)[i[:, None], cols]
    x = np.where(left[:, None, :], z["scores"], -np.inf)
    x = np.take_along_axis(x, cols[:, None, :], axis=2)
    assert np.array_equal(e.min(1), np.load(OUT / f"geometry-{ds}.npz")["four"])
    return dict(
        pref=-cost[i[:, None], cols],
        errors=e,
        scores=x,
        lexical=np.tile(np.arange(5), (len(e), 1)),
    )


def prof(z):
    s = z["scores"]
    e = z["errors"]
    x = s - s.max(2, keepdims=True)
    mask = e[:, None, :] == e.min(1)[:, None, None]
    return np.stack(
        [
            np.logaddexp.reduce(x / t, axis=2)
            - np.logaddexp.reduce(np.where(mask, x / t, -np.inf), axis=2)
            for t in GRID
        ],
        axis=2,
    )


def fit(first, second, keep):
    target = second[keep].sum(0)
    w = beta(first + target)
    local = beta(target)
    local *= w.sum() / local.sum()
    return {"SS": w, "DD": local, "single_d": np.array([0.0, 0.0, 0.0, 4.0])}


def scores(dev1, dev2, test, weights, keep, mask):
    out = {}
    params = {}
    for key, w in weights.items():
        loss = curve(dev2, w)[:, keep].sum(1)
        if key == "SS":
            loss += curve(dev1, w).sum(1)
        index = int(loss.argmin())
        e = curve(test, w)
        out[key] = e[index, mask]
        out["base"] = e[0, mask]
        params[key] = dict(w=w.tolist(), alpha=name(index))
    return out, params


def main():
    t = TARGET[1]
    a, b = MIX
    d1, d2, te = [Risk(ds) for ds in [a, b, t]]
    g, h = [records(ds)[0] for ds in [b, t]]

    def pairs(ids):
        return np.array([(v[1], v[3]) for v in ids])

    allids = np.vstack([pairs(g), pairs(h)])
    keys, ix = np.unique(allids.ravel(), return_inverse=True)
    fold = (np.random.default_rng(371).permutation(len(keys)) % 5)[ix].reshape(-1, 2)
    tr, ts = fold[: len(g)], np.sort(fold[len(g) :], axis=1)
    reports = []
    predictions = {}
    seen = np.zeros(len(h), dtype=int)
    orig1 = np.load(OUT / f"profile-{a}.npz")["profile"].sum(0)
    orig2 = np.load(OUT / f"profile-{b}.npz")["profile"]
    four1 = prof(four(a, 0.48)).sum(0)
    four2 = prof(four(b, 0.48))
    for pair in np.unique(ts, axis=0):
        test = (ts == pair).all(1)
        seen += test
        keep = ~np.isin(tr, pair).any(1)
        for j in (5, 6):
            hold = {h[k][j] for k in np.flatnonzero(test)}
            keep &= np.array([r[j] not in hold for r in g])
        assert not set(pairs(g)[keep].ravel()) & set(pairs(h)[test].ravel())
        assert keep.sum() > 0
        arg = winner(d1.surface + d2.aggregate(keep.astype(int)), d1.grid, "constant")
        result = {"reestimated": te.errors(arg)[test]}
        report = dict(
            fold=pair.tolist(), n=int(test.sum()), dev_rows=int(keep.sum()), lam=arg[2]
        )
        for label, p, q, sets in [
            ("five", orig1, orig2, [data(n) for n in (a, b, t)]),
            ("four", four1, four2, [four(n, arg[2]) for n in (a, b, t)]),
        ]:
            pred, config = scores(*sets, fit(p, q, keep), keep, test)
            report[label] = config
            result.update({label + "_" + k: v for k, v in pred.items()})
        reports.append(report)
        for k, v in result.items():
            predictions.setdefault(k, np.full(len(h), -1, dtype=int))[test] = v
    assert (seen == 1).all() and all((v >= 0).all() for v in predictions.values())
    assert np.array_equal(predictions["five_base"], te.geo["bayes"])
    out = {k: int(v.sum()) for k, v in predictions.items()}
    print(out, flush=True)
    print(
        "folds",
        len(reports),
        "training",
        min(r["dev_rows"] for r in reports),
        max(r["dev_rows"] for r in reports),
        flush=True,
    )
    c = np.load(OUT / f"control-{t}.npz")
    a4 = predictions["four_base"]
    b4 = predictions["four_DD"]
    e = predictions["four_single_d"]
    gaps = {
        "DD-B4": b4 - a4,
        "DD-SS": b4 - predictions["four_SS"],
        "DD-B": b4 - predictions["reestimated"],
        "single-B4": e - a4,
        "single-DD": e - b4,
        "single-native": e - c["native"],
        "mix-native": c["cal"] - c["native"],
        "mix-B": c["cal"] - te.geo["bayes"],
    }
    ci = {
        str(j): intervals(te.units, np.array([v[j] for v in h]), gaps, 970 + j)
        for j in (1, 3, 5)
    }
    report = dict(errors=out, checks=ci, folds=reports)
    np.savez_compressed(OUT / "isolate.npz", **predictions)
    save("isolate.json", report)


if __name__ == "__main__":
    main()
