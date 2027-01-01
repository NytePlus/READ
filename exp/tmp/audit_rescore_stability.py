# Hold the fusion strength fixed for scale attribution; resample development groups and refit all four temperatures.
# dataset     B      errors_joint_p025  median   p975     better_of_1000
# LS-clean    814    748.98             768.0    798.0    998
# LS-other    1648   1460.97            1493.5   1590.0   1000
# ASRU-test   14636  13760.0            13780.0  13834.0  1000
# TALCS-test  30189  29063.0            29186.0  29755.0  1000
from functools import lru_cache
import numpy as np
from exp.tmp.audit_rescore_data import GROUPS, OUT, save, load
from exp.tmp.audit_rescore_eval import intervals
from exp.tmp.audit_rescore_transfer import data, beta, curve, MIX, TARGET
from exp.tmp.audit_rescore_evidence import WEIGHTS


def counts(g, B, rng):
    keys, ix = np.unique(g, return_inverse=True)
    n = len(keys)
    draws = rng.integers(n, size=(B, n)) + np.arange(B)[:, None] * n
    freq = np.bincount(draws.ravel(), minlength=n * B).reshape(B, n)
    return freq[:, ix]


def main_refit(language, dev, test, B=1000):
    rng = np.random.default_rng(2027)
    freq = {ds: counts(data(ds)["g"], B, rng) for ds in dev}
    sums = []
    for ds in dev:
        h = np.load(OUT / f"profile-{ds}.npz")["profile"]
        sums.append((freq[ds] @ h.reshape(len(h), -1)).reshape(B, *h.shape[1:]))
    inverse = beta(sum(sums))
    weights, ix, strata = np.unique(
        inverse, axis=0, return_inverse=True, return_counts=True
    )
    print(language, len(weights), int(strata.max()), flush=True)
    results = {ds: np.empty(B, dtype=int) for ds in test}
    coeff = np.empty(B, dtype=int)
    for k, w in enumerate(weights):
        keep = ix == k
        risks = sum(freq[n][keep].astype(float) @ curve(data(n), w).T for n in dev)
        coef = risks.argmin(1)
        coeff[keep] = coef
        for ds in test:
            results[ds][keep] = curve(data(ds), w).sum(1)[coef]

    def quantile(v):
        return np.quantile(v, [0.025, 0.5, 0.975], axis=0).tolist()

    def readable(j):
        return float(WEIGHTS[j]) if np.isfinite(WEIGHTS[j]) else "ASR"

    out = dict(
        nboot=B,
        n_temperatures=len(weights),
        temp=quantile(1.0 / inverse),
        alpha=[
            readable(j)
            for j in np.quantile(coeff, [0.025, 0.5, 0.975], method="nearest")
        ],
        endpoint=int((coeff == len(WEIGHTS) - 1).sum()),
        zero=int((coeff == 0).sum()),
        estimates={},
    )
    for ds, v in results.items():
        b = int(data(ds)["B"].sum())
        out["estimates"][ds] = dict(
            errors=quantile(v),
            delta=quantile(v - b),
            diff_pp=quantile((v - b) * 100 / data(ds)["units"].sum()),
            improved=int((v < b).sum()),
        )
    save(f"fit-fusion-{language}.json", out)
    print(language, out["alpha"], out["estimates"], flush=True)


@lru_cache(None)
def fitted(ds, key):
    obj = load("transfer.json")["model"]["params"]
    i = TARGET.index(ds)
    return np.array(obj[key][i]["w"]), obj[key][i]["index"]


def decompose():
    out = {}
    for i, (dev, ds) in enumerate(zip(MIX, TARGET, strict=True)):
        z = data(ds)
        shared, j = fitted(ds, "SS")
        domain, later = fitted(ds, "DD")
        _, other = fitted(ds, "SD")
        assert np.isclose(shared.sum(), domain.sum())
        x = curve(z, shared)
        y = curve(z, domain)
        info = {}
        for name, index in [("fixed", j), ("alpha_S", other), ("alpha_D", later)]:
            info[name] = dict(
                alpha=float(WEIGHTS[index]),
                shared=int(x[index].sum()),
                domain=int(y[index].sum()),
            )
        a, b, c, d = x[j], x[other], y[j], y[later]
        ref = np.load(OUT / f"transfer-{ds}.npz")
        assert all(
            np.array_equal(q, ref[k])
            for q, k in zip((a, b, d), ("SS", "SD", "DD"), strict=True)
        )
        gaps = {
            "strength_only": b - a,
            "relative_only": c - a,
            "remaining": d - c,
            "both": d - a,
            "interaction": (d - c) - (b - a),
        }
        state = intervals(z["units"], z["g"], gaps, i + 186)
        for k, v in gaps.items():
            state[k]["diff"] = int(v.sum())
        info["ci"] = state
        # All-combinations table for distinguishing changes in relative scale from shifts in the common coefficient.
        seen = curve(data(dev), shared)
        local = curve(data(dev), domain)
        info["dev"] = [
            int(v.sum()) for v in [seen[j], seen[other], local[j], local[later]]
        ]
        out[ds] = info
        print(
            ds,
            [int(v.sum()) for v in (a, b, c, d)],
            np.round(state["relative_only"]["ci95"], 4),
            flush=True,
        )
    save("decompose.json", out)


if __name__ == "__main__":
    decompose()
    for name, (dev, test) in GROUPS.items():
        main_refit(name, dev, test)
