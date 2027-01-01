# Re-select regressions in a TALCS group-disjoint evaluation and test transfer without fitting target labels.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Top kernel+ transfer to ASRU | TALCS
# AISHELL2 | 0.48443 | 0.36069
# Ali | 0.08681 | 0.03984
# ASRU | 0.02961 | 0.08181
# TALCS | 0.03670 | 0.01661
# AISHELL | 0.93739 | 0.90939
import numpy as np
from exp.tmp.audit_nemo_course_data import (
    OUT,
    NAMES,
    SEED,
    data,
    save,
    load,
    subset,
    scores,
    temperature,
)
from exp.tmp.audit_nemo_course_context import cvc, evalc, scalar, target, paths
from exp.tmp.audit_nemo_course_confidence import bootstrap
from exp.tmp.audit_nemo_course_run import inputs


def strict(mode):
    d = data("TALCS", "dev", mode)
    t = data("TALCS", "test", mode)
    groups = np.unique(np.r_[d["g"], t["g"]])
    v = np.random.default_rng(SEED).permutation(len(groups)) % 5
    a = v[np.searchsorted(groups, d["g"])]
    b = v[np.searchsorted(groups, t["g"])]
    selected = []
    preds = {}
    for i in range(5):
        train = subset(d, a != i)
        val = subset(t, b == i)
        assert not set(train["g"]) & set(val["g"])
        best = cvc(train, mode)
        _, p = evalc(train, val, mode, best)
        picks = {}
        for task, row in best.items():
            m = min(row, key=lambda k: row[k]["cv"])
            choices = [("selected", m), ("reference", "kernel_text")]
            if task != "order":
                choices.append(("mean", "mean"))
            for label, key in choices:
                dest = preds.setdefault(task, {}).setdefault(
                    label, np.zeros_like(target(t, task))
                )
                dest[b == i] = p[task][key]
            picks[task] = m
        selected.append(picks)
    report = {"selection": selected, "groups": len(groups)}
    for task, row in preds.items():
        z = target(t, task)
        if task == "order":
            row["mean"] = temperature(t["s"], np.inf)
        stats = {
            m: scores(p, z) if task == "order" else scalar(p, z) for m, p in row.items()
        }
        diff = (row["selected"] - z) ** 2 - (row["mean"] - z) ** 2
        key = load(OUT / f"{task}-{mode}-TALCS.json")["kernel_text"]["bs"]
        report[task] = {
            "bs": {m: a["bs"] for m, a in stats.items()},
            "full_kernel": key,
            "ci": bootstrap(t["g"], [diff if diff.ndim == 1 else diff.sum(1)])[0],
        }
    print(mode, report, flush=True)
    return report


def transfer():
    # Fixed model class for every source; only development hyperparameters used.
    all_rows = {}
    for name in NAMES:
        d = data(name, "dev")
        lam = load(OUT / f"top-unique-{name}.json")["kernel_text"]["selected"]
        row = all_rows[name] = {}
        for dataset in NAMES:
            b = data(dataset, "test")
            pred = next(
                p
                for m, h, p in paths(d, inputs(b), True, d["y"])
                if m == "kernel" and h == lam
            )
            row[dataset] = scalar(pred[:, 0].clip(0, 1), b["y"][:, 0])["bs"]
        assert np.isclose(
            row[name], load(OUT / f"top-unique-{name}.json")["kernel_text"]["bs"]
        )
    return all_rows


if __name__ == "__main__":
    save(
        OUT / "robust.json",
        {"transfer": transfer(), **{m: strict(m) for m in ["unique", "all"]}},
    )
