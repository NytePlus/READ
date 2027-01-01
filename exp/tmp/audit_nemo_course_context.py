# Contrast proper multicandidate forecasts with direct scalar regression for the original top rank.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Top prevalence | Regression | Top ECE
# AISHELL2 | 0.24931 | 0.17907 | 0.05491
# Ali | 0.08540 | 0.06245 | 0.01510
# ASRU | 0.03487 | 0.02961 | 0.01137
# TALCS | 0.01793 | 0.01661 | 0.00910
# AISHELL | 0.03467 | 0.03301 | 0.01824
import numpy as np
from sklearn.preprocessing import SplineTransformer
from sklearn.kernel_approximation import Nystroem
from scipy.spatial.distance import pdist
from exp.tmp.audit_nemo_course_data import (
    OUT,
    NAMES,
    data,
    folds,
    subset,
    proj,
    tie_avg,
    save,
    SEED,
    check,
)
from exp.tmp.audit_nemo_course_models import mat
from exp.tmp.audit_nemo_course_run import inputs

LAMS = [1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0]


def paths(d, w, extra, target):
    # All standardizers, centers, knots and bandwidths are fit on the training part.
    x, t = mat(d, w, extra)
    y = target - target.mean(0)

    def ridge_path(x, t, label):
        a = x - x.mean(0)
        b = t - x.mean(0)
        val, u = np.linalg.eigh(a.T @ a / len(x))
        v = u.T @ (a.T @ y / len(x))
        for lam in LAMS:
            b0 = u @ (v / (val.clip(0)[:, None] + lam))
            yield label, str(lam), target.mean(0) + b @ b0

    yield from ridge_path(x, t, "linear")
    keep = np.array([len(np.unique(c)) > 6 for c in x.T])
    basis = SplineTransformer(
        n_knots=5, degree=3, include_bias=False, extrapolation="constant"
    )
    a = basis.fit_transform(x[:, keep])
    b = basis.transform(t[:, keep])
    yield from ridge_path(np.c_[x[:, ~keep], a], np.c_[t[:, ~keep], b], "additive")
    sample = np.random.default_rng(SEED).permutation(len(x))[:500]
    sig2 = max(0.01, np.median(pdist(x[sample], "sqeuclidean")))
    kernel = Nystroem(gamma=1 / sig2, n_components=min(len(x), 128), random_state=SEED)
    yield from ridge_path(kernel.fit_transform(x), kernel.transform(t), "kernel")


def produce(d, w, extra, mode):
    y = d["y"]
    target = np.c_[y, y[:, 0] > 0] if mode == "all" else y
    suff = "_text" if extra else ""
    if not extra:
        k = np.isfinite(d["s"]).sum(1)
        h = np.isfinite(w["s"]).sum(1)
        p = np.array(
            [
                target[k == j].mean(0) if (k == j).any() else target.mean(0)
                for j in [2, 3, 4]
            ]
        )
        yield "mean", "0", np.broadcast_to(target.mean(0), (len(h), target.shape[1]))
        yield "count", "0", p[h - 2]
    for m, key, p in paths(d, w, extra, target):
        yield m + suff, key, p


def collect(d, b, mode):
    for extra in [False, True]:
        for m, h, p in produce(d, inputs(b), extra, mode):
            if m.startswith(("additive", "kernel")):
                yield "order", m, h, proj(tie_avg(p[:, :4], b["s"]), b["s"])
            yield "top", m, h, p[:, 0].clip(0, 1)
            if mode == "all":
                yield "hit", m, h, p[:, 4].clip(0, 1)


def target(d, task):
    return (
        d["y"]
        if task == "order"
        else (d["y"][:, 0] > 0).astype(float)
        if task == "hit"
        else d["y"][:, 0]
    )


def scalar(p, y):
    idx = np.minimum(9, (p * 10).astype(int))
    n = np.bincount(idx, minlength=10)
    hits = np.bincount(idx, weights=y, minlength=10)
    preds = np.bincount(idx, weights=p, minlength=10)
    return dict(
        bs=((p - y) ** 2).mean(),
        ece=np.abs(preds - hits).sum() / len(p),
        avg=p.mean(),
        rate=y.mean(),
        count=n.tolist(),
        pred=preds.tolist(),
        hit=hits.tolist(),
    )


def cvc(d, mode):
    fold = folds(d)
    trials = {}
    for j in range(5):
        a, b = subset(d, fold != j), subset(d, fold == j)
        for task, m, h, p in collect(a, b, mode):
            if task == "order":
                check(p, b["s"])
            z = target(b, task)
            err = ((p - z) ** 2).sum()
            trials.setdefault(task, {}).setdefault(m, {}).setdefault(h, []).append(err)
    best = {}
    for task, row in trials.items():
        col = best[task] = {}
        for m, s in row.items():
            assert all(len(v) == 5 for v in s.values())
            grid = {k: sum(v) / len(d["s"]) for k, v in s.items()}
            k = min(grid, key=grid.get)
            col[m] = dict(selected=k, cv=grid[k], grid=grid)
    return best


def evalc(d, b, mode, best):
    from exp.tmp.audit_nemo_course_data import scores

    results = {}
    preds = {}
    for task, m, h, p in collect(d, b, mode):
        row = best[task][m]
        if h != row["selected"]:
            continue
        z = target(b, task)
        if task == "order":
            check(p, b["s"], z)
            stats = scores(p, z)
            stats.update(
                flat=(np.abs(p[:, 0] - 1 / np.isfinite(b["s"]).sum(1)) < 1e-7).mean(),
                meta={},
            )
        else:
            stats = scalar(p, z)
        results.setdefault(task, {})[m] = dict(**row, **stats)
        preds.setdefault(task, {})[m] = p
    return results, preds


def main():
    for mode in ["unique", "all"]:
        for name in NAMES:
            d = data(name, "dev", mode)
            best = cvc(d, mode)
            save(OUT / "choices" / f"context-{mode}-{name}.json", best)
            b = data(name, "test", mode)
            r, p = evalc(d, b, mode, best)
            for task, row in r.items():
                tag = OUT / f"{task}-{mode}-{name}"
                np.savez_compressed(str(tag) + ".npz", **p[task])
                save(str(tag) + ".json", row)
                m = min(row, key=lambda x: row[x]["cv"])
                print(
                    mode,
                    name,
                    task,
                    m,
                    round(row[m]["bs"], 5),
                    round(row[m]["ece"], 5),
                    flush=True,
                )


if __name__ == "__main__":
    main()
