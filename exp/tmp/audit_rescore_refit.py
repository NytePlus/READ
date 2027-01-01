# Diagnose estimation error by refitting nested policies on grouped development splits and bootstrap draws.
# dev           constant_oof  utterance_oof  segment_oof  length_oof
# en            829           823            820          835
# zh-en         26588         26520          26401        27592
# LS-dev-other  1470          1469           1452         1411
# ASRU-dev      16029         15963          15948        15709
# TALCS-dev     10322         10277          10282        10756
import numpy as np
from collections import Counter
from exp.tmp.audit_rescore_class import (
    Risk,
    ARGS,
    FAMILIES,
    DOMAIN,
    ORIG,
    winner,
    eligible,
)
from exp.tmp.audit_rescore_data import TEST, lang, save, load


def split(groups, rng):
    values, ix = np.unique(groups, return_inverse=True)
    return (rng.permutation(len(values)) % 5)[ix]


def refit(sets, test, seed, B=1000):
    rng = np.random.default_rng(seed)
    grid = sets[0].grid
    assert all(np.array_equal(a.grid, grid) for a in [*sets, *test])
    total = sum(a.surface for a in sets)
    cv = {family: [] for family in FAMILIES}
    folds = {a.ds: split(a.g, rng) for a in sets}
    fitted = {}
    for family in FAMILIES:
        fitted[family] = dict(
            arg=winner(total, grid, family), train=int(total[eligible(family)].min())
        )
    for f in range(5):
        train = sum(a.aggregate((folds[a.ds] != f).astype(int)) for a in sets)
        for family in FAMILIES:
            arg = winner(train, grid, family)
            valid = {a.ds: int(a.errors(arg)[folds[a.ds] == f].sum()) for a in sets}
            cv[family].append(dict(arg=arg, held=valid))
    for k, rec in fitted.items():
        rec.update(oof=sum(sum(w["held"].values()) for w in cv[k]), folds=cv[k])
    resampled = {f: [] for f in FAMILIES}
    index = [np.unique(a.g, return_inverse=True) for a in sets]
    for _ in range(B):
        costs = np.zeros_like(total)
        for a, (groups, i) in zip(sets, index, strict=True):
            m = len(groups)
            mult = np.bincount(rng.integers(m, size=m), minlength=m)
            costs += a.aggregate(mult[i])
        for k in FAMILIES:
            arg = winner(costs, grid, k)
            pos = ARGS.index(arg[:2])
            j = np.searchsorted(grid, arg[2])
            resampled[k].append([*arg[1:], *[a.surface[pos, j] for a in test]])

    def summary(v):
        return np.quantile(v, [0.025, 0.5, 0.975]).tolist()

    for k, rec in fitted.items():
        z = np.array(resampled[k])
        rec["nonzero"] = float((z[:, 0] != 0).mean())
        rec["sign"] = [int((z[:, 0] < 0).sum()), int((z[:, 0] > 0).sum())]
        rec["count"] = dict(sorted(Counter(z[:, 0].tolist()).items()))
        rec["lambda_q"] = summary(z[:, 1])
        rec["sensitivity"] = {}
        for i, a in enumerate(test):
            delta = z[:, i + 2] - np.asarray(resampled["constant"])[:, i + 2]
            rec["sensitivity"][a.ds] = dict(
                errors=summary(z[:, i + 2]),
                delta=summary(delta),
                improve=float((delta < 0).mean()),
                harm=float((delta > 0).mean()),
            )
    return dict(nboot=B, seed=seed, result=fitted)


def main():
    base = {d: Risk(d) for d in DOMAIN.values()}
    test = {d: Risk(d) for d in TEST}
    groups = {**ORIG, **{k: [k] for k in DOMAIN.values() if k != "LS-dev-clean"}}
    report = {}
    for j, (name, dsets) in enumerate(groups.items()):
        if name in ORIG:
            target = [test[t] for t in TEST if lang(t) == name]
        else:
            target = [test[t] for t in TEST if DOMAIN[t] == name]
        report[name] = refit([base[t] for t in dsets], target, 2007 + j)
        d = report[name]["result"]
        print(
            name,
            [
                (k, w["arg"][1:], w["train"], w["oof"], w["nonzero"])
                for k, w in d.items()
            ],
            flush=True,
        )
        if name in ORIG:
            assert all(
                tuple(load("dev-choice.json")[target[0].ds]["original"][k][0])
                == w["arg"]
                for k, w in d.items()
            )
        save("refit.json", report)


if __name__ == "__main__":
    main()
