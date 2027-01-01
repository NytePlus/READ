# Isolate the effects of domain selection, shortlist expansion and the training loss on the same Table 2 data.
# dataset    new_texts   delta_B   delta_F   delta_F_refit   extra_errors_if_hit_tuned
# LS-clean   68          -8        -11       -19             0
# LS-other   156          0         -8        -9              0
# ASRU-test  1636        -68       -221      -206            60
# TALCS-test 3456         717       144       410            569
# Repeated mixed-dev fivefold CV   more hits   more edits   opposite domain winners   F wins overall
# 50                              50          49           50                        39
import json
import numpy as np
from exp.tmp.audit_rescore_data import (
    OUT,
    ASR,
    GROUPS,
    load,
    save,
    lang,
    wer,
    read_rows,
)
from exp.tmp.audit_rescore_class import Risk
from exp.tmp.audit_rescore_transfer import data, curve, beta, name, SYSTEMS
from exp.tmp.audit_rescore_isolate import prof
from exp.tmp.audit_rescore_evidence import WEIGHTS
from exp.tmp.audit_rescore_diagnostics import stats
from exp.tmp.audit_rescore_eval import intervals, paired
from exp.tmp.audit_rescore_refit import split

OMNI = np.array([0.0, 0.0, 0.0, 4.0])


def remove_splice(z):
    # Eliminate only the new text, preserving energies, relative ordering and tie resolution for every other entry.
    keep = (np.arange(5)[None, :, None] == z["source"][:, None, :]).any(2)
    assert keep.any(1).all()
    assert np.array_equal(keep[:, 1:], np.isfinite(z["pref"][:, 1:]))
    return dict(
        pref=np.where(keep, z["pref"], -np.inf),
        scores=np.where(keep[:, None, :], z["scores"], -np.inf),
        errors=np.where(keep, z["errors"], np.inf),
        lexical=z["lexical"],
    )


def select(weights, sets):
    x = [curve(z, weights) for z in sets]
    hit = sum((y > z["errors"].min(1)).sum(1) for y, z in zip(x, sets, strict=True))
    edit = sum(y.sum(1) for y in x)
    return int(edit.argmin()), int(hit.argmin())


def training(dev):
    full = [data(n) for n in dev]
    four = [remove_splice(z) for z in full]
    w = beta(sum(prof(z).sum(0) for z in full))
    t = beta(sum(prof(z).sum(0) for z in four))
    assert np.allclose(
        1.0 / w, [load("evidence.json")[lang(dev[0])]["thermo"][n] for n in SYSTEMS]
    )
    return dict(
        full=(w, *select(w, full)),
        four=(t, *select(t, four)),
        single=(OMNI, *select(OMNI, full)),
    )


def summarize_loss(values, oracle, i):
    y = values[i]
    gap = y - oracle
    assert (gap >= 0).all()
    miss = int((gap > 0).sum())
    return dict(
        alpha=name(i),
        errors=int(y.sum()),
        miss=miss,
        excess=int(gap.sum()),
        severity=int(gap.sum()) - miss,
    )


def small_cost_check(n, z, F4, B4, choice):
    # Independent edit alignment of the old/new hypotheses, with the original high-substitution convention.
    gains = {}
    for key, old, new in [("B", B4, np.zeros(len(B4), int)), ("F", F4, choice)]:
        gains[key] = dict(
            old=np.zeros(5, int), new=np.zeros(5, int), switches=int((old != new).sum())
        )
    with (ASR / f"{n}.jsonl").open() as f:
        for i, (row, line) in enumerate(zip(read_rows(n), f, strict=True)):
            if B4[i] == 0 and choice[i] == F4[i]:
                continue
            item = json.loads(line)
            assert item["id"] == row["uid"]
            count = stats(row["ref"])
            for key, old, new in [("B", B4[i], 0), ("F", F4[i], choice[i])]:
                if old == new:
                    continue
                assert new == 0
                for label, j in [("old", old), ("new", new)]:
                    parts = count(wer(item["texts"][j], lang(n)))
                    assert parts[0] == z["errors"][i, j]
                    gains[key][label] += parts
            count.cache_clear()
    return {
        k: dict(
            old=y["old"].tolist(),
            new=y["new"].tolist(),
            delta=(y["new"] - y["old"]).tolist(),
            switches=y["switches"],
        )
        for k, y in gains.items()
    }


def experiment(n, train, index):
    w, i, h = train["full"]
    t, u, _ = train["four"]
    _, j, f = train["single"]
    z = data(n)
    k = remove_splice(z)
    c = np.load(OUT / f"control-{n}.npz")
    e = curve(z, w)
    m = curve(z, OMNI)
    e4 = curve(k, w)
    p4 = curve(k, t)
    o4 = k["errors"].min(1).astype(int)
    o5 = z["errors"].min(1).astype(int)
    B = e[0]
    F = e[i]
    J = m[j]
    B4 = e4[0]
    F4 = e4[i]
    assert (
        np.array_equal(B, z["B"])
        and np.array_equal(F, c["cal"])
        and np.array_equal(J, c["single"])
    )
    assert np.array_equal(B4, c["base4"]) and np.array_equal(F4, c["mix4"])
    mask = ~np.isfinite(k["pref"][:, 0])
    assert np.all((o5 <= o4) & ((o4 == o5) | mask))
    assert not ((F4 != F) & ~mask).any()
    assert not ((B4 != B) & ~mask).any()
    score = k["pref"] + WEIGHTS[i] * (k["scores"] * w[None, :, None]).mean(1)
    path = score.argmax(1)
    base = k["pref"].argmax(1)
    assert np.array_equal(k["errors"][np.arange(len(path)), path], F4)
    edits = small_cost_check(n, z, path, base, c["pick"])
    assert (
        edits["F"]["delta"][0] == (F - F4).sum()
        and edits["B"]["delta"][0] == (B - B4).sum()
    )
    oracle_drop = o4 - o5
    # New coverage can be realized only when the added Bayes splice is selected.
    # Score differences above that amount can also close part of the old selection gap.
    captured = oracle_drop * (c["pick"] == 0)
    saved = (F4 - F).clip(min=0)
    harm = (F - F4).clip(min=0)
    repaired = saved - captured
    assert np.all(repaired >= 0) and np.all(repaired <= F4 - o4)
    assert np.array_equal(captured + repaired - harm, F4 - F)
    out = {
        "splice": dict(
            new=int(mask.sum()),
            real_gain=int((oracle_drop > 0).sum()),
            coverage=int(oracle_drop.sum()),
            used_coverage=int(captured.sum()),
            used_rows=int((captured > 0).sum()),
            corrected_old_gap=int(repaired.sum()),
            damage=int(harm.sum()),
            edits=edits,
        )
    }
    gap = {}
    for label, a, b in [
        ("B", B, B4),
        ("F", F, F4),
        ("F_refit", F, p4[u]),
        ("J", J, curve(k, OMNI)[j]),
    ]:
        delta = a - b
        regret = delta + oracle_drop
        gap[label + "_expand"] = delta
        gap[label + "_regret"] = regret
        out["splice"][label] = dict(
            K4=int(b.sum()),
            K5=int(a.sum()),
            regret4=int((b - o4).sum()),
            regret5=int((a - o5).sum()),
            **paired(a, b),
        )
    for label, v, x, y in [("F", e, i, h), ("J", m, j, f)]:
        gap[label + "_hit_minus_edit"] = v[y] - v[x]
        out[label + "_loss"] = {
            k: summarize_loss(v, o5, idx) for k, idx in [("hit", y), ("edit", x)]
        }
    params = load("dev-choice.json")[n]
    a = Risk(n)
    cells = [
        a.errors(params[d][family][0])
        for d in ["original", "domain"]
        for family in ["constant", "segment"]
    ]
    u0, u1, v0, v1 = cells
    out["factorial"] = [int(v.sum()) for v in cells]
    gap.update(
        shared_dynamic=u1 - u0,
        local_dynamic=v1 - v0,
        local_scalar=v0 - u0,
        pooled_minus_domain=u1 - v0,
        interaction=(v1 - v0) - (u1 - u0),
    )
    gap["F_vs_native"] = F - c["native"]
    gap["J_vs_native"] = J - c["native"]
    if n.endswith("-test"):
        tr = np.load(OUT / f"transfer-{n}.npz")
        gap["J_local_vs_native"] = tr["single_d"] - c["native"]
        gap["F_local_vs_native"] = tr["DD"] - c["native"]
    censored = c["native"] >= 100
    out["tail"] = dict(
        n=int(censored.sum()), raw_edits=int(c["native"][censored].sum()), all={}
    )
    for key, d in list(gap.items()):
        if not key.endswith("_vs_native"):
            continue
        out["tail"]["all"][key] = dict(
            **paired(c["native"] + d, c["native"]),
            impact=int(d[censored].sum()),
            rest=int(d[~censored].sum()),
            max_trimmed=[int(d.sum() - np.sort(d)[:p].sum()) for p in [1, 2, 5, 10]],
        )
    out["ci"] = intervals(z["units"], z["g"], gap, 3020 + index)
    for key, d in gap.items():
        out["ci"][key]["diff"] = int(d.sum())
    if censored.any():
        out["tail"]["rest_ci"] = intervals(
            z["units"][~censored],
            z["g"][~censored],
            {key: v[~censored] for key, v in gap.items() if key.endswith("_vs_native")},
            722 + index,
        )
    return out


def crossfit(dev, seed, profiles, bank):
    rng = np.random.default_rng(seed)
    sets = [data(n) for n in dev]
    folds = [split(z["g"], rng) for z in sets]
    out = {}
    for label in ["F", "J"]:
        totals = {n: np.zeros((2, 2), int) for n in dev}
        coefficients = []
        for a in range(5):
            w = (
                beta(
                    sum(p[v != a].sum(0) for p, v in zip(profiles, folds, strict=True))
                )
                if label == "F"
                else OMNI
            )
            key = tuple(w)
            if key not in bank:
                bank[key] = [curve(z, w) for z in sets]
            x = bank[key]
            miss = [v > z["errors"].min(1) for z, v in zip(sets, x, strict=True)]
            choices = [
                int(
                    sum(
                        v[:, m != a].sum(1) for v, m in zip(terms, folds, strict=True)
                    ).argmin()
                )
                for terms in [x, miss]
            ]
            coefficients.append([name(j) for j in choices])
            for n, v, b, m in zip(dev, x, miss, folds, strict=True):
                totals[n][:, 0] += v[choices][:, m == a].sum(1)
                totals[n][:, 1] += b[choices][:, m == a].sum(1)
        out[label] = dict(
            coefficients=coefficients, totals={n: z.tolist() for n, z in totals.items()}
        )
    return out


def sensitivity(dev):
    # Preserve the two original splits and vary only the assignment of whole development groups.
    profiles = [np.load(OUT / f"profile-{n}.npz")["profile"] for n in dev]
    bank = {}
    anchor = crossfit(dev, 727, profiles, bank)
    if len(dev) == 1:
        return dict(oof=anchor)
    assert list(dev) == ["ASRU-dev", "TALCS-dev"]
    value = load("value.json")["oof"]
    records = []
    for seed in range(700, 750):
        trial = anchor if seed == 727 else crossfit(dev, seed, profiles, bank)
        f, j = (np.asarray([trial[k]["totals"][n] for n in dev]) for k in ("F", "J"))
        edits, misses = (f[:, 1] - f[:, 0]).sum(0)
        delta = f[:, 0, 0] - j[:, 0, 0]
        if seed == 704:
            assert delta.tolist() == value["delta"]
        records.append(
            [seed, int(edits), int(misses), *delta.tolist(), int(delta.sum())]
        )
    _, e, m, a, t, total = np.asarray(records).T
    stability = dict(
        fields=[
            "seed",
            "extra_edits_hit",
            "extra_misses_hit",
            "F_minus_J_ASRU",
            "F_minus_J_TALCS",
            "F_minus_J_total",
        ],
        records=records,
        n=len(records),
        worse_edits=int((e > 0).sum()),
        more_hits=int((m < 0).sum()),
        conflict=int(((m < 0) & (e > 0)).sum()),
        opposite=int(((a < 0) & (t > 0)).sum()),
        F_wins=int((total < 0).sum()),
        ties=int((total == 0).sum()),
        percentile=[0, 25, 50, 75, 100],
        ranges={
            k: np.percentile(v, [0, 25, 50, 75, 100]).tolist()
            for k, v in zip(
                ("extra_edits", "extra_misses", "ASRU", "TALCS", "pooled"),
                (e, m, a, t, total),
                strict=True,
            )
        },
    )
    print(
        "Repeated CV",
        {k: v for k, v in stability.items() if k != "records"},
        flush=True,
    )
    return dict(oof=anchor, repeated=stability)


def main():
    result = {}
    for lg, (dev, test) in GROUPS.items():
        train = training(dev)
        result[lg] = dict(
            refit={
                k: dict(w=w.tolist(), edit=name(a), hit=name(b))
                for k, (w, a, b) in train.items()
            },
            **sensitivity(dev),
        )
        for i, n in enumerate(test):
            v = experiment(n, train, i)
            result[n] = v
            print(
                n,
                v["factorial"],
                [v["splice"][k]["diff"] for k in ("B", "F", "F_refit")],
                v["F_loss"],
                flush=True,
            )
    save("contrasts.json", result)


if __name__ == "__main__":
    main()
