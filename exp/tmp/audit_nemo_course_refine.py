# Test scalar post-calibration using two levels of group splits, never fitting to test reliability bins.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Top raw regression | Second stage
# AISHELL2 | 0.17907 | 0.17756
# Ali | 0.06245 | 0.06184
# ASRU | 0.02961 | 0.02903
# TALCS | 0.01661 | 0.01642
# AISHELL | 0.03301 | 0.03301
import numpy as np
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from exp.tmp.audit_nemo_course_data import (
    OUT,
    NAMES,
    load,
    save,
    data,
    folds,
    subset,
    SEED,
)
from exp.tmp.audit_nemo_course_context import produce
from exp.tmp.audit_nemo_course_confidence import bootstrap, details
from exp.tmp.audit_nemo_course_run import inputs


def options(a, b, mode):
    for extra in [False, True]:
        for m, k, p in produce(a, inputs(b), extra, mode):
            yield (m, k), p[:, 0 if mode == "unique" else 4].clip(0, 1)


def basefit(d, mode):
    _, g = np.unique(d["g"], return_inverse=True)
    n = int(g.max() + 1)
    f = np.random.default_rng(SEED).permutation(n)[g] % min(n, 5)
    oof = {}
    y = (d["y"][:, 0] > 0).astype(float)
    for j in np.unique(f):
        for key, p in options(subset(d, f != j), subset(d, f == j), mode):
            oof.setdefault(key, np.zeros(len(f)))[f == j] = p
    best = min(oof, key=lambda k: ((oof[k] - y) ** 2).mean())
    return best, oof[best], y


def maps(x, y, t):
    # Each map uses the original scalar score, never changes any ASR prediction.
    yield "identity", t
    slope = max(0.0, np.mean((x - x.mean()) * (y - y.mean())) / max(x.var(), 1e-9))
    yield "affine", np.clip(y.mean() + slope * (t - x.mean()), 0, 1)
    yield "isotonic", IsotonicRegression(out_of_bounds="clip").fit(x, y).predict(t)
    loc, ix, c = np.unique(np.round(x, 3), return_inverse=True, return_counts=True)
    mu = np.bincount(ix, weights=y) / c
    a, back = np.unique(np.round(t, 3), return_inverse=True)
    for h in [0.015, 0.05, 0.1]:
        weights = softmax(
            np.log(c) - 0.5 * ((a[:, None] - loc[None, :]) / h) ** 2, axis=1
        )
        yield f"local{h}", (weights @ mu)[back]


def run(n, mode):
    dev = data(n, "dev", mode)
    f = folds(dev)
    cv = {}
    for j in range(5):
        a, b = subset(dev, f != j), subset(dev, f == j)
        k, x, y = basefit(a, mode)
        t = next(p for key, p in options(a, b, mode) if key == k)
        for m, q in maps(x, y, t):
            cv[m] = cv.get(m, 0) + np.square(q - (b["y"][:, 0] > 0)).sum() / len(f)
    chosen = min(cv, key=cv.get)
    k, x, y = basefit(dev, mode)
    stem = OUT / f"{'top' if mode == 'unique' else 'hit'}-{mode}-{n}"
    summary = load(str(stem) + ".json")
    assert (
        k[0] == min(summary, key=lambda m: summary[m]["cv"])
        and k[1] == summary[k[0]]["selected"]
    )
    with np.load(str(stem) + ".npz") as a:
        t = a[k[0]]
    b = data(n, "test", mode)
    truth = (b["y"][:, 0] > 0).astype(float)
    preds = dict(maps(x, y, t))
    model = {m: details(p, truth) for m, p in preds.items()}
    diff = np.square(preds[chosen] - truth) - np.square(t - truth)
    bins = np.searchsorted(np.quantile(t, np.arange(0.1, 1, 0.1)), t, side="left")
    same_bins = [
        [
            int((bins == j).sum()),
            t[bins == j].mean(),
            preds[chosen][bins == j].mean(),
            truth[bins == j].mean(),
        ]
        for j in np.unique(bins)
    ]
    out = dict(
        same_bins=same_bins,
        cv=cv,
        selected=chosen,
        method=k,
        bs_diff=diff.mean(),
        ci=bootstrap(b["g"], [diff], 3000)[0],
        models=model,
    )
    print(
        n,
        mode,
        chosen,
        [
            (m, round(model[m]["bs"], 6), round(model[m]["ece"], 5))
            for m in ["identity", chosen]
        ],
        flush=True,
    )
    return out


if __name__ == "__main__":
    for n in NAMES:
        p = OUT / f"refine-{n}.json"
        save(p, {m: run(n, m) for m in ["unique", "all"]})
