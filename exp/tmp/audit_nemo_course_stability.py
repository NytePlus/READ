# Refit models after resampling development groups; separate predictive variance from squared residual.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Variance of basis | Kernel+ | Direct top
# AISHELL2 | 0.00099 | 0.00352 | 0.00154
# Ali | 0.00080 | 0.00320 | 0.00236
# ASRU | 0.00000 | 0.00034 | 0.00059
# TALCS | 0.00000 | 0.00266 | 0.00071
# AISHELL | 0.00006 | 0.00057 | 0.00035
import numpy as np
from exp.tmp.audit_nemo_course_data import (
    OUT,
    NAMES,
    SEED,
    data,
    load,
    save,
    subset,
    temperature,
    loss,
    proj,
    tie_avg,
)
from exp.tmp.audit_nemo_course_models import TEMPS, fit_basis
from exp.tmp.audit_nemo_course_run import inputs
from exp.tmp.audit_nemo_course_context import paths


def fit(d, t, idx, table, choices):
    a = subset(d, idx)
    t0 = TEMPS[table[idx].mean(0).argmin()]
    yield "temp", temperature(t["s"], t0)
    z = fit_basis(a, inputs(t), float(choices["basis"]["selected"]))
    yield "basis", proj(tie_avg(z, t["s"]), t["s"])
    for m, h, z in paths(a, inputs(t), True, a["y"]):
        m = m + "_text"
        if m == "linear_text":
            continue
        if h == choices[m]["selected"]:
            yield m, proj(tie_avg(z, t["s"]), t["s"])
        if h == choices["scalar"]["selected"] and m == choices["scalar"]["name"]:
            yield "scalar", z[:, :1].clip(0, 1)


def decompose(name, reps):
    d, t = data(name, "dev"), data(name, "test")
    cp = load(OUT / f"classic-unique-{name}-0-42.json")
    ad = load(OUT / f"order-unique-{name}.json")
    top = load(OUT / f"top-unique-{name}.json")
    m = min(top, key=lambda k: top[k]["cv"])
    ch = {
        "temp": cp["temp"],
        "basis": cp["basis"],
        "scalar": dict(name=m, **top[m]),
        **{k: v for k, v in ad.items() if k.endswith("_text")},
    }
    table = np.stack([loss(temperature(d["s"], h), d["y"]) for h in TEMPS], 1)
    ids = np.arange(len(d["s"]))
    groups, ix = np.unique(d["g"], return_inverse=True)
    parts = [np.where(ix == j)[0] for j in range(len(groups))]
    rng = np.random.default_rng(SEED)
    res = {}
    for label, p in fit(d, d, ids, table, ch):
        y = d["y"][:, : p.shape[1]]
        err = loss(p, y).mean()
        val = ch[label]["cv"]
        res[label] = dict(train=err, cv=val, gap=val - err)
    assert res.keys() == ch.keys()

    def test_outputs(idx):
        return dict(fit(d, t, idx, table, ch))

    for label, p in test_outputs(ids).items():
        y = t["y"][:, : p.shape[1]]
        assert np.isclose(loss(p, y).mean(), ch[label]["bs"])
    total = {k: 0.0 for k in ch}
    total2 = {k: 0.0 for k in ch}
    perf = {k: [] for k in ch}
    for _ in range(reps):
        idx = np.concatenate(
            [parts[i] for i in rng.integers(0, len(parts), len(parts))]
        )
        for label, p in test_outputs(idx).items():
            total[label] += p / reps
            total2[label] += p**2 / reps
            perf[label].append(loss(p, t["y"][:, : p.shape[1]]).mean())
    for k, v in total.items():
        resid = loss(v, t["y"][:, : v.shape[1]]).mean()
        var = (total2[k] - v**2).sum(1).mean()
        assert np.isclose(resid + var, np.mean(perf[k]))
        res[k].update(
            residual=resid,
            variance=var,
            total=resid + var,
            percentiles=np.quantile(perf[k], [0.025, 0.975]).tolist(),
            reps=reps,
            name=m if k == "scalar" else k,
        )
    return res


if __name__ == "__main__":
    for n in NAMES:
        p = OUT / f"stability-{n}.json"
        if not p.exists():
            r = decompose(n, 200)
            save(p, r)
            print(
                n,
                [
                    (k, round(v["variance"], 6), round(v["gap"], 6))
                    for k, v in r.items()
                ],
                flush=True,
            )
