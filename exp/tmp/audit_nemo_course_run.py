# Use grouped dev folds for every hyperparameter and store test predictions for paired analyses.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Temperature | Score-only selection | Open selection
# AISHELL2 | 0.49997 | 0.48265 | 0.48739
# Ali | 0.64909 | 0.61186 | 0.58721
# ASRU | 0.67372 | 0.67372 | 0.66969
# TALCS | 0.71834 | 0.71763 | 0.69092
# AISHELL | 0.07006 | 0.06846 | 0.06626
import argparse
import time
import numpy as np
from exp.tmp.audit_nemo_course_data import (
    OUT,
    NAMES,
    folds,
    data,
    save,
    subset,
    check,
    loss,
    scores,
)
from exp.tmp.audit_nemo_course_models import classic


def inputs(d):
    # Avoid even passing labels or group identifiers to the inference step.
    return {k: d[k] for k in ["s", "f"]}


def fit(d, w, kind, extra, seed):
    if kind == "classic":
        return classic(d, inputs(w), extra)
    from exp.tmp.audit_nemo_course_neural import neural

    return neural(d, inputs(w), extra, seed, kind)


def cv(dev, kind="classic", extra=False, seed=42):
    v = folds(dev)
    trials = {}
    for j in range(5):
        h = v == j
        a, b = subset(dev, ~h), subset(dev, h)
        assert not set(a["g"]).intersection(b["g"])
        for (m, k), (p, _) in fit(a, b, kind, extra, seed).items():
            check(p, b["s"])
            trials.setdefault(m, {}).setdefault(k, []).append(loss(p, b["y"]).sum())
    best = {}
    for m, c in trials.items():
        assert all(len(vals) == 5 for vals in c.values())
        mean = {k: sum(v) / len(dev["y"]) for k, v in c.items()}
        p = min(mean, key=mean.get)
        best[m] = {"selected": p, "cv": mean[p], "grid": mean}
    return best


def evaluate(dev, test, best, kind="classic", extra=False, seed=42):
    results = {}
    preds = {}
    for (m, k), (p, meta) in fit(dev, test, kind, extra, seed).items():
        if best[m]["selected"] != k:
            continue
        check(p, test["s"], test["y"])
        k0 = np.isfinite(test["s"]).sum(1)
        flat = (np.abs(p[:, 0] - 1 / k0) < 1e-7).mean()
        results[m] = dict(**best[m], meta=meta, **scores(p, test["y"]), flat=flat)
        preds[m] = p
    assert set(best) == set(results)
    return results, preds


def job(n, mode, kind, extra, seed, redo):
    tag = f"{kind}-{mode}-{n}-{int(extra)}-{seed}"
    dest = OUT / f"{tag}.json"
    if dest.exists() and not redo:
        return
    start = time.time()
    dev = data(n, "dev", mode)
    choice = cv(dev, kind, extra, seed)
    save(OUT / "choices" / f"{tag}.json", choice)
    test = data(n, "test", mode)
    r, p = evaluate(dev, test, choice, kind, extra, seed)
    np.savez_compressed(OUT / f"{tag}.npz", **p)
    save(dest, r)
    print(
        tag,
        "sec",
        round(time.time() - start, 2),
        "dev pick",
        min(choice, key=lambda m: choice[m]["cv"]),
        [(m, round(a["bs"], 5)) for m, a in r.items()],
        flush=True,
    )


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("kind", choices=["classic", "neural", "diffusion"])
    arg.add_argument("--extra", nargs="+", type=int, default=[0, 1])
    arg.add_argument("--mode", nargs="+", default=["unique", "all"])
    arg.add_argument("--name", nargs="+", default=NAMES)
    arg.add_argument("--seed", nargs="+", type=int, default=[42])
    arg.add_argument("--redo", action="store_true")
    a = arg.parse_args()
    for mode in a.mode:
        for n in a.name:
            for extra in a.extra:
                for seed in a.seed:
                    job(n, mode, a.kind, extra, seed, a.redo)


if __name__ == "__main__":
    main()
