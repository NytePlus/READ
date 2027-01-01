# Cross language-level and within-domain estimation of relative model scale and total score strength.
# dataset     pooled  strength_local  relative_local  both_local  swapped
# ASRU-test   13766   13826           13962           13962       14189
# TALCS-test  29186   29063           27985           27910       31764
from functools import lru_cache
import numpy as np
from exp.tmp.audit_rescore_sources import inputs, SYSTEMS
from exp.tmp.audit_rescore_data import OUT, DEV, GROUPS, save, load
from exp.tmp.audit_rescore_evidence import WEIGHTS
from exp.tmp.audit_rescore_eval import intervals, paired

GRID = np.logspace(-1, 3, 81)
MIX = ["ASRU-dev", "TALCS-dev"]
TARGET = ["ASRU-test", "TALCS-test"]
VARIANTS = ["SS", "SD", "DS", "DD", "swap", "single_d"]


@lru_cache(None)
def data(ds):
    z = inputs(ds)
    geo = np.load(OUT / f"geometry-{ds}.npz")
    z.update(g=geo["g"], units=geo["units"], B=geo["bayes"])
    return z


def nll_curves(ds):
    cache = OUT / f"profile-{ds}.npz"
    z = data(ds)
    e = z["errors"]
    mask = e == e.min(1, keepdims=True)
    x = z["scores"]
    x = x - x.max(2, keepdims=True)
    profile = np.empty((len(e), len(SYSTEMS), len(GRID)), dtype=float)
    for i, t in enumerate(GRID):
        a = x / t
        profile[:, :, i] = np.logaddexp.reduce(a, axis=-1) - np.logaddexp.reduce(
            np.where(mask[:, None, :], a, -np.inf), axis=-1
        )
    assert np.isfinite(profile).all()
    np.savez_compressed(cache, profile=profile)
    return profile


def beta(profile):
    return 1.0 / GRID[np.argmin(profile, axis=-1)]


def curve(z, w):
    # Mask padding independently; no zero times negative infinity.
    ok = np.isfinite(z["pref"])
    a = np.where(
        ok,
        (np.where(ok[:, None, :], z["scores"], 0) * w[None, :, None]).sum(1) / 4.0,
        -np.inf,
    )
    b = z["pref"]
    e = z["errors"]
    i = np.arange(len(e))
    order = z["lexical"]
    end = order[i, a[i[:, None], order].argmax(1)]
    return np.array(
        [
            e[i, (b if t == 0 else b + t * a).argmax(1) if np.isfinite(t) else end]
            for t in WEIGHTS
        ],
        dtype=np.int32,
    )


def name(j):
    return float(WEIGHTS[j]) if np.isfinite(WEIGHTS[j]) else "ASR"


def select(profiles, masks):
    totals = [p[m].sum(0) for p, m in zip(profiles, masks, strict=True)]
    shared = beta(sum(totals))
    raw = [beta(p) for p in totals]
    separate = [w * (shared.sum() / w.sum()) for w in raw]
    omni = np.array([0.0, 0.0, 0.0, 4.0])
    # Optimise alpha for the original common scale, the direction-only contrast and Omni alone.
    base = {}
    for k, weights in [("S", [shared] * 2), ("D", separate), ("O", [omni] * 2)]:
        risks = [
            curve(data(n), w)[:, m].sum(1)
            for n, m, w in zip(MIX, masks, weights, strict=True)
        ]
        base[k + "S"] = [(w, int(sum(risks).argmin())) for w in weights]
        base[k + "D"] = [
            (w, int(r.argmin())) for w, r in zip(weights, risks, strict=True)
        ]
    base["swap"] = base["DD"][::-1]
    base["single_d"] = base["OD"]
    params = {}
    for key in VARIANTS:
        params[key] = [dict(w=w.tolist(), alpha=name(j), index=j) for w, j in base[key]]
    return dict(
        T=[(1.0 / w).tolist() for w in [shared, *raw]],
        shares=[(w / w.sum()).tolist() for w in [shared, *raw]],
        params=params,
    )


def apply(p, ds, i):
    z = data(ds)
    bank = {}
    out = {}
    for k, settings in p["params"].items():
        item = settings[i]
        key = tuple(item["w"])
        if key not in bank:
            bank[key] = curve(z, np.array(key))
        out[k] = bank[key][item["index"]]
        if k in ("SS", "DS"):
            out[k + "_asr"] = bank[key][-1]
    return out


def summarize(ds, preds, seed):
    z = data(ds)
    probs = np.load(OUT / f"control-{ds}.npz")
    a = {
        **preds,
        "native": probs["native"],
        "single": probs["single"],
        "B": z["B"],
        "mix": probs["cal"],
        "identity": probs["identity"],
    }
    report = {k: int(v.sum()) for k, v in a.items()}
    comps = [
        ("DD", k)
        for k in [
            "SS",
            "SD",
            "DS",
            "native",
            "B",
            "single",
            "single_d",
            "identity",
            "mix",
        ]
    ] + [
        ("DS", "SS"),
        ("SD", "SS"),
        ("single", "native"),
        ("single_d", "native"),
        ("single_d", "single"),
        ("DS", "single"),
        ("SS", "mix"),
    ]
    gap = {k + "-" + h: a[k] - a[h] for k, h in comps}
    ci = intervals(z["units"], z["g"], gap, seed)
    for k, h in comps:
        ci[k + "-" + h].update(paired(a[k], a[h]))
    return dict(errors=report, ci=ci)


def main():
    profiles = {ds: nll_curves(ds) for ds in DEV}
    for language, (dev, held) in GROUPS.items():
        t = 1.0 / beta(sum(profiles[n].sum(0) for n in dev))
        original = load("evidence.json")[language]
        assert np.allclose(t, [original["thermo"][s] for s in SYSTEMS])
        for ds in dev + held:
            assert np.array_equal(
                curve(data(ds), 1.0 / t)[original["by_edit"]],
                np.load(OUT / f"evidence-{ds}.npz")["edit"],
            )
    pp = [profiles[n] for n in MIX]
    masks = [np.ones(len(p), bool) for p in pp]
    p = select(pp, masks)
    print(p["T"], p["shares"], flush=True)
    print(
        {k: [z["alpha"] for z in configs] for k, configs in p["params"].items()},
        flush=True,
    )
    report = dict(model=p, dev={}, test={})
    for i, (train, ds) in enumerate(zip(MIX, TARGET, strict=True)):
        report["dev"][train] = {k: int(v.sum()) for k, v in apply(p, train, i).items()}
        a = apply(p, ds, i)
        np.savez_compressed(OUT / f"transfer-{ds}.npz", **a)
        report["test"][ds] = summarize(ds, a, 420 + i)
        assert np.array_equal(a["SS"], np.load(OUT / f"control-{ds}.npz")["cal"])
        print(ds, report["dev"][train], report["test"][ds]["errors"], flush=True)
    # Prefix-matched split: each TALCS test group is scored once, with no matching dev prefix in its fit.
    tr = data(MIX[-1])["g"]
    te = data(TARGET[-1])["g"]
    values, ix = np.unique(np.r_[tr, te], return_inverse=True)
    fold = (np.random.default_rng(111).permutation(len(values)) % 5)[ix]
    left, right = fold[: len(tr)], fold[len(tr) :]
    folds = []
    predictions = {}
    for f in range(5):
        m = right == f
        keep = left != f
        assert not set(tr[keep]) & set(te[m])
        model = select(pp, [masks[0], keep])
        folds.append(dict(n_dev=int(keep.sum()), n_test=int(m.sum()), model=model))
        for k, h in apply(model, TARGET[-1], 1).items():
            predictions.setdefault(k, np.full(len(te), -1, dtype=int))[m] = h[m]
    assert all((v >= 0).all() for v in predictions.values())
    report["disjoint"] = dict(
        shared=len(set(tr) & set(te)),
        dev=len(set(tr)),
        test=len(set(te)),
        folds=folds,
        **summarize(TARGET[-1], predictions, 111),
    )
    print("disjoint", report["disjoint"]["errors"], flush=True)
    np.savez_compressed(OUT / "disjoint-TALCS-test.npz", **predictions)
    save("transfer.json", report)


if __name__ == "__main__":
    main()
