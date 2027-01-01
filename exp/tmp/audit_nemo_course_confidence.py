# Evaluate top-candidate reliability against prevalence, rank-count, and temperature baselines.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Top prevalence | Regression | Top ECE
# AISHELL2 | 0.24931 | 0.17907 | 0.05491
# Ali | 0.08540 | 0.06245 | 0.01510
# ASRU | 0.03487 | 0.02961 | 0.01137
# TALCS | 0.01793 | 0.01661 | 0.00910
# AISHELL | 0.03467 | 0.03301 | 0.01824
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from exp.tmp.audit_nemo_course_data import OUT, NAMES, load, save, data, SEED
from exp.tmp.audit_nemo_course_context import scalar, target


def bootstrap(g, columns, reps=5000):
    # Each draw resamples clusters with replacement and recomputes a ratio of sums.
    u, ix = np.unique(g, return_inverse=True)
    mat = np.stack([np.bincount(ix, weights=v) for v in [np.ones(len(g)), *columns]], 1)
    rng = np.random.default_rng(SEED)
    out = []
    for start in range(0, reps, 50):
        idx = rng.integers(0, len(u), (min(50, reps - start), len(u)))
        b = mat[idx].sum(1)
        out.append(b[:, 1:] / b[:, 0:1])
    return np.stack(
        [np.quantile(z, [0.005, 0.025, 0.975, 0.995]) for z in np.vstack(out).T]
    ).tolist()


def details(p, y):
    r = scalar(p, y)
    if not ((y == 0) | (y == 1)).all():
        return r
    r["auc"] = float(roc_auc_score(y, p))
    r["ap"] = float(average_precision_score(y, p))
    q = np.quantile(p, np.arange(0.1, 1, 0.1))
    idx = np.searchsorted(q, p, side="left")
    r["bins_q"] = [
        [int((idx == i).sum()), p[idx == i].mean(), y[idx == i].mean()]
        for i in range(10)
        if (idx == i).any()
    ]
    r["ece_q"] = sum(n * abs(mu - rate) for n, mu, rate in r["bins_q"]) / len(y)
    return r


def get(name, mode, task):
    d = data(name, "test", mode)
    y = target(d, task)
    stem = OUT / f"{task}-{mode}-{name}"
    summary = load(str(stem) + ".json")
    sel = min(summary, key=lambda m: summary[m]["cv"])
    base = min(
        [k for k in summary if not k.endswith("_text")], key=lambda m: summary[m]["cv"]
    )
    with np.load(str(stem) + ".npz") as a:
        p = {k: a[k] for k in a.files}
    with np.load(OUT / f"classic-{mode}-{name}-0-42.npz") as a:
        p.update(temp=a["temp"][:, 0], uniform=a["uniform"][:, 0], raw=a["raw"][:, 0])
    rows = {
        k: dict(**details(v, y), cv=summary[k]["cv"] if k in summary else None)
        for k, v in p.items()
    }
    compare = ["mean", "count", "temp", base]
    diff = [(p[sel] - y) ** 2 - (p[m] - y) ** 2 for m in compare]
    ci = bootstrap(d["g"], diff)
    # Top probability of a normalized score vector is not intended to predict the inclusive hit event.
    res = dict(
        n=len(y),
        models=rows,
        selected=sel,
        score=base,
        ci=dict(zip(compare, ci, strict=True)),
    )
    print(
        name,
        mode,
        task,
        sel,
        base,
        [round(rows[m]["bs"], 6) for m in ["mean", "count", base, sel]],
        "auc",
        round(rows[sel].get("auc", 0), 4),
        "ap",
        round(rows[sel].get("ap", 0), 4),
        "ci vs mean",
        np.round(ci[0], 6),
        flush=True,
    )
    return res


def main():
    res = {k: {} for k in ["unique", "all", "hit"]}
    for n in NAMES:
        res["unique"][n] = get(n, "unique", "top")
        res["all"][n] = get(n, "all", "top")
        res["hit"][n] = get(n, "all", "hit")
    save(OUT / "confidence.json", res)


if __name__ == "__main__":
    main()
