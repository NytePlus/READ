# Separate in-sample action-class bounds from held-out paired regret, movement and uncertainty.
# dataset     saved  added  net_delta  pp_low95  pp_high95
# LS-clean    118    60     -58        -0.1841   -0.0368
# LS-other    291    120    -171       -0.4069   -0.2446
# ASRU-test   1928   1058   -870       -0.5016   -0.354
# TALCS-test  3045   2042   -1003      -0.3781   -0.2216
import numpy as np
from exp.tmp.audit_rescore_data import ALL, TEST, OUT, load, save
from exp.tmp.audit_rescore_class import Risk, ORIG, FAMILIES


def global_bound(geo):
    cuts, ix = np.unique(geo["thresholds"], return_inverse=True)
    totals = (
        int(geo["read"].sum())
        + np.r_[0, np.bincount(ix, weights=geo["jumps"]).cumsum()]
    )
    x = int(totals.argmin())
    best = int(totals[x])
    assert geo["sentence"].sum() <= best <= geo["bayes"].sum()
    return dict(
        opt=best,
        pieces=len(totals),
        nmin=int((totals == best).sum()),
        first=[
            float(cuts[x - 1]) if x else None,
            float(cuts[x]) if x < len(cuts) else None,
        ],
    )


def paired(errors, others):
    d = errors - others
    return dict(
        diff=int(d.sum()),
        saved=int(-d[d < 0].sum()),
        added=int(d[d > 0].sum()),
        better=int((d < 0).sum()),
        equal=int((d == 0).sum()),
        worse=int((d > 0).sum()),
    )


def intervals(units, groups, gaps, seed, B=10000):
    # Resample complete paired groups. The denominator varies on every draw.
    rng = np.random.default_rng(seed)
    unique, ix = np.unique(groups, return_inverse=True)
    k = len(unique)
    mat = np.column_stack([np.bincount(ix, weights=h) for h in [units, *gaps.values()]])
    out = []
    for a in range(0, B, 100):
        n = min(100, B - a)
        bootstrap = rng.integers(k, size=(n, k)) + k * np.arange(n)[:, None]
        counts = np.bincount(bootstrap.ravel(), minlength=k * n).reshape(n, k)
        totals = counts @ mat
        out.append(100.0 * totals[:, 1:] / totals[:, :1])
    q = np.quantile(np.vstack(out), [0.00625, 0.025, 0.975, 0.99375], axis=0).T
    return {
        key: dict(pp=float(100 * v.sum() / units.sum()), ci95=[lo, hi], ci9875=[w, z])
        for (key, v), (w, lo, hi, z) in zip(gaps.items(), q.tolist(), strict=True)
    }


def analyze(name, choices, seed):
    a = Risk(name)
    g = a.geo
    info = load(f"geo-{name}.json")
    info.update(global_bound(g))
    info.update(
        n=len(a.units),
        groups=len(set(a.g)),
        max_actions=int(g["actions"].max()),
        fixed=int((g["nseg"] == 0).sum()),
        perfect_possible=int((g["full"] == 0).sum()),
        reducible=int((g["full"] < g["bayes"]).sum()),
        scalar_help=int((g["sentence"] < g["bayes"]).sum()),
    )
    data = {"geom": info}
    if name not in TEST:
        return data
    z = dict(np.load(OUT / f"evidence-{name}.npz"))
    control = dict(np.load(OUT / f"control-{name}.npz"))
    scores = {
        "B": g["bayes"],
        "read": g["read"],
        "asr": z["asr"],
        "raw_asr": z["raw_asr"],
        "mix": z["edit"],
        "alpha_oracle": z["grid_oracle"],
        "pair_oracle": z["pair_oracle"],
    }
    scores.update(
        {k: v for k, v in control.items() if k not in ["pick", "cal", "oracle4"]}
    )
    for label, d in choices[name].items():
        for fam, (arg, _) in d.items():
            x = a.errors(arg)
            if fam == "constant" and label == "original":
                assert np.array_equal(x, scores["B"])
            scores[label + "_" + fam] = x
    assert np.array_equal(scores["mix"], control["cal"])
    assert np.array_equal(z["edit"], z["mass"])
    assert np.all(g["short"] <= z["grid_oracle"])
    assert np.all(z["grid_oracle"] <= z["pair_oracle"])
    assert np.all(g["sentence"] <= scores["original_utterance"])
    assert np.all(g["segment"] <= scores["original_segment"])
    compare = {k: ("B", v) for k, v in scores.items() if k != "B" and "oracle" not in k}
    for k in ["native", "aligned", "asr", "raw", "identity", "single", "mix4", "base4"]:
        compare[f"mix_vs_{k}"] = (k, scores["mix"])
    compare["mix4_vs_base4"] = ("base4", scores["mix4"])
    compare["mix4_vs_native"] = ("native", scores["mix4"])
    for fam in FAMILIES[1:]:
        compare["domain_extra_" + fam] = ("domain_constant", scores["domain_" + fam])
    gaps = {k: v - scores[other] for k, (other, v) in compare.items()}
    stats = intervals(a.units, a.g, gaps, seed)
    for key, (other, v) in compare.items():
        stats[key].update(paired(v, scores[other]))
    if name == "ASRU-test":
        from exp.tmp.audit_rescore_data import read_rows

        ids = np.asarray([int(r["uid"].split("-")[-1]) for r in read_rows(name)])
        data["blocks"] = {
            str(k): intervals(
                a.units,
                (ids - 1) // k,
                {h: gaps[h] for h in ["mix", "mix_vs_native", "original_segment"]},
                seed + k,
            )
            for k in [50, 200]
        }
    data["scores"] = {k: int(v.sum()) for k, v in scores.items()}
    data["paired"] = stats
    d = scores["mix"] - scores["B"]
    choice_changed = z["changed"]
    assert (choice_changed == (control["pick"] != 0)).all()
    info["mix_changed"] = int(choice_changed.sum())
    info["mix_unchanged_error"] = int((choice_changed & (d == 0)).sum())
    for key in ["sentence", "segment", "pareto", "full"]:
        low = g[key]
        data["mix_vs_" + key] = paired(scores["mix"], low)
        mask = scores["mix"] < low
        data["mix_vs_" + key]["B_savings_on_better"] = int(-d[mask].sum())
    union = z["pair_oracle"]
    data["outside_endpoints"] = paired(scores["mix"], union)
    data["where"] = {}
    for label, mask in [
        ("no_room", g["bayes"] == g["full"]),
        ("scalar", g["bayes"] > g["sentence"]),
        ("blocked", (g["bayes"] > g["full"]) & (g["bayes"] == g["sentence"])),
    ]:
        data["where"][label] = paired(scores["mix"][mask], scores["B"][mask])
        data["where"][label]["n"] = int(mask.sum())
    return data


def shift(dev, choices):
    out = {}
    for family in FAMILIES[1:]:
        rows = []
        for tr, te in zip(ORIG["zh-en"], ["ASRU-test", "TALCS-test"], strict=True):
            a = Risk(tr)
            arg = choices[te]["original"][family][0]
            d = dev[te]
            rows.append(
                dict(
                    dev=tr,
                    test=te,
                    u=int(a.units.sum()),
                    v=d["geom"]["units"],
                    train=int((a.errors(arg) - a.geo["bayes"]).sum()),
                    held=d["paired"]["original_" + family]["diff"],
                )
            )
        u = sum(o["u"] for o in rows)
        v = sum(o["v"] for o in rows)
        train = 100 * sum(o["train"] for o in rows) / u
        reweighted = 100 * sum(o["train"] * o["v"] / o["u"] for o in rows) / v
        held = 100 * sum(o["held"] for o in rows) / v
        out[family] = dict(
            rows=rows,
            train=train,
            reweighted=reweighted,
            held=held,
            composition=reweighted - train,
            within=held - reweighted,
        )
    return out


def main():
    choices = load("dev-choice.json")
    data = {ds: analyze(ds, choices, 20270101 + k) for k, ds in enumerate(ALL)}
    save("summary.json", data)
    save("shift.json", shift(data, choices))
    for ds in TEST:
        s = data[ds]
        print(ds, s["geom"]["opt"], s["geom"]["first"], s["scores"], flush=True)
        print(
            "mix", s["paired"]["mix"], "on unreachable", s["mix_vs_segment"], flush=True
        )


if __name__ == "__main__":
    main()
