# Separate raw score magnitudes from length, Roman-letter share and normalized empty-candidate features.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Top score-only | Add length | All inputs
# AISHELL2 | 0.17937 | 0.17782 | 0.17955
# Ali | 0.07069 | 0.06154 | 0.06245
# ASRU | 0.03266 | 0.03196 | 0.02961
# TALCS | 0.01724 | 0.01672 | 0.01661
# AISHELL | 0.03411 | 0.03307 | 0.03301
import numpy as np
from exp.tmp.audit_nemo_course_data import (
    OUT,
    NAMES,
    data,
    save,
    folds,
    subset,
    proj,
    tie_avg,
    loss,
)
from exp.tmp.audit_nemo_course_context import paths
from exp.tmp.audit_nemo_course_run import inputs
from exp.tmp.audit_nemo_course_confidence import bootstrap


def transform(d, name):
    w = inputs(d)
    if name == "rank_text":
        # Preserve rank and K but remove score gaps; keep original tie structure for output.
        w["s"] = np.where(np.isfinite(w["s"]), 0.0, -np.inf)
    else:
        mask = {
            "len": [1, 0, 0],
            "english": [0, 1, 0],
            "empty": [0, 0, 1],
            "len_english": [1, 1, 0],
        }[name]
        w["f"] = w["f"] * np.array(mask)
    return w


def fit(d, b, kind, choice=None):
    for label, key, p in paths(transform(d, kind), transform(b, kind), True, d["y"]):
        if label != "kernel":
            continue
        if choice is None or choice["top"] == key:
            yield "top", key, p[:, :1].clip(0, 1)
        if choice is None or choice["order"] == key:
            yield "order", key, proj(tie_avg(p, b["s"]), b["s"])


def err(task, p, b):
    return loss(p, b["y"][:, : p.shape[1]])


def run(name):
    d, t = [data(name, k) for k in ["dev", "test"]]
    v = folds(d)
    pred = {"top": {}, "order": {}}
    for task in pred:
        with np.load(OUT / f"{task}-unique-{name}.npz") as z:
            for m, k in [("kernel", "score"), ("kernel_text", "full")]:
                pred[task][k] = z[m].reshape(len(t["s"]), -1)
    for kind in ["len", "english", "empty", "len_english", "rank_text"]:
        cv = {k: {} for k in pred}
        for j in range(5):
            a, b = subset(d, v != j), subset(d, v == j)
            for task, key, p in fit(a, b, kind):
                cv[task].setdefault(key, []).append(err(task, p, b).sum())
        choice = {k: min(r, key=lambda j: sum(r[j])) for k, r in cv.items()}
        for task, key, p in fit(d, t, kind, choice):
            pred[task][kind] = p
    out = {}
    for task, row in pred.items():
        losses = {k: err(task, p, t) for k, p in row.items()}
        ci = bootstrap(
            t["g"],
            [losses["full"] - losses[m] for m in ["score", "len", "rank_text"]],
            2000,
        )
        result = {
            "ci_full_minus": dict(zip(["score", "len", "rank_text"], ci, strict=True))
        }
        v0 = t["zh"]
        for g, i in [
            ("all", np.ones(len(v0), bool)),
            ("zh", v0),
            ("nonzh", ~v0),
            ("empty", t["f"][:, :, 2].max(1) == 1),
            ("nonempty", t["f"][:, :, 2].max(1) == 0),
        ]:
            if i.sum() >= 50:
                result[g] = dict(
                    n=int(i.sum()), **{k: v[i].mean() for k, v in losses.items()}
                )
        out[task] = result
        print(
            name, task, [round(float(z), 5) for z in result["all"].values()], flush=True
        )
    return out


if __name__ == "__main__":
    for n in NAMES:
        f = OUT / f"ablate-{n}.json"
        if not f.exists():
            save(f, run(n))
