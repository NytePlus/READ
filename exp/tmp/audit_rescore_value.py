# Measure the value of knowing the evaluation domain for two fixed score rules, allowing their pooled ranking to reverse.
# contrast     ASRU  TALCS  pooled  domain_value
# development  -448  392    -56     392
# out_of_fold  -376  382    6       376
# test         -389  1390   1001    389
import numpy as np
from exp.tmp.audit_rescore_data import OUT, save
from exp.tmp.audit_rescore_refit import split
from exp.tmp.audit_rescore_stability import counts
from exp.tmp.audit_rescore_transfer import MIX, TARGET, data, beta, curve, name


def crossing(a, b):
    if a < 0 < b:
        return float(b / (b - a))
    return None


def value(gaps, units):
    sums = np.array([e.sum() for e in gaps], dtype=int)
    magnitudes = np.array([np.abs(e).sum() for e in gaps], dtype=int)
    scale = np.array([v.sum() for v in units], dtype=int)
    rates = 100 * sums / scale
    whole = int(sums.sum())
    domain = int(np.abs(sums).sum())
    observed = int(magnitudes.sum())
    assert observed >= domain >= abs(whole)
    oracle = (observed - abs(whole)) // 2
    gain = (domain - abs(whole)) // 2
    assert min(0, whole) - sum(min(0, s) for s in sums) == gain
    return dict(
        delta=sums.tolist(),
        pp=rates.tolist(),
        abs_edits=magnitudes.tolist(),
        pooled=whole,
        domain_gain=gain,
        domain_gain_pp=float(100 * gain / scale.sum()),
        oracle_gain=oracle,
        fraction=float(gain / oracle) if oracle else None,
        boundary=crossing(*rates),
        proportion=float(scale[0] / scale.sum()),
    )


def evidence(ds):
    c = np.load(OUT / f"control-{ds}.npz")
    return c["cal"] - c["single"]


def compare():
    dev = [data(n) for n in MIX]
    u = [z["units"] for z in dev]
    labels = [evidence(n) for n in MIX]
    held = [evidence(n) for n in TARGET]
    state = dict(
        dev=value(labels, u), test=value(held, [data(n)["units"] for n in TARGET])
    )
    profiles = [np.load(OUT / f"profile-{n}.npz")["profile"] for n in MIX]
    scores = [curve(z, np.array([0.0, 0.0, 0.0, 4.0])) for z in dev]

    def refit(masks):
        weights = beta(sum(s[m].sum(0) for s, m in zip(profiles, masks, strict=True)))
        a = [curve(z, weights) for z in dev]
        i, j = [
            int(
                sum(
                    h[:, mask].sum(1) for h, mask in zip(y, masks, strict=True)
                ).argmin()
            )
            for y in (a, scores)
        ]
        gaps = [x[i] - v[j] for x, v in zip(a, scores, strict=True)]
        return gaps, (name(i), name(j))

    checked, _ = refit([np.ones(len(v), bool) for v in u])
    assert all(np.array_equal(x, y) for x, y in zip(checked, labels, strict=True))
    rng = np.random.default_rng(704)
    fold = [split(z["g"], rng) for z in dev]
    oof = [np.zeros_like(v) for v in u]
    details = []
    for f in range(5):
        keep = [m != f for m in fold]
        gaps, alpha = refit(keep)
        for out, d, m in zip(oof, gaps, keep, strict=True):
            out[~m] = d[~m]
        tr = [int(d[m].sum()) for d, m in zip(gaps, keep, strict=True)]
        val = [int(d[~m].sum()) for d, m in zip(gaps, keep, strict=True)]
        details.append(dict(train=tr, valid=val, coefficients=alpha))
    state["oof"] = value(oof, u)
    state["folds"] = details
    # Group bootstrap: refit temperatures, F and J and characterise sensitivity, with the original shortlist fixed.
    B = 1000
    freq = [counts(z["g"], B, rng) for z in dev]
    p = sum(
        (h @ x.reshape(len(x), -1)).reshape(B, *x.shape[1:])
        for h, x in zip(freq, profiles, strict=True)
    )
    weights, ix = np.unique(beta(p), axis=0, return_inverse=True)
    rates = np.empty((B, 2))
    deltas = np.empty((B, 2))
    for j, w in enumerate(weights):
        m = ix == j
        rows = [f[m].astype(float) for f in freq]
        current = []
        for methods in ([curve(z, w) for z in dev], scores):
            costs = np.stack(
                [a @ v.T for a, v in zip(rows, methods, strict=True)], axis=1
            )
            i = costs.sum(1).argmin(1)
            current.append(costs[np.arange(len(i)), :, i])
        deltas[m] = current[0] - current[1]
        rates[m] = deltas[m] / np.stack(
            [a @ v for a, v in zip(rows, u, strict=True)], axis=1
        )
    split_sign = (deltas[:, 0] < 0) & (deltas[:, 1] > 0)
    threshold = rates[split_sign, 1] / (rates[split_sign, 1] - rates[split_sign, 0])
    state["bootstrap"] = dict(
        n=B,
        opposite=int(split_sign.sum()),
        F_low=int((deltas.sum(1) < 0).sum()),
        tie=int((deltas.sum(1) == 0).sum()),
        boundary_given_opposite=np.quantile(threshold, [0.025, 0.5, 0.975]).tolist(),
    )
    save("value.json", state)
    print(state, flush=True)


if __name__ == "__main__":
    compare()
