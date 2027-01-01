# Verify score geometry, edit-distance minimisation, historical endpoint decisions and the complete decomposition.
# case                             verified
# rational_hulls                   5000
# random_lattices                  1000
# mixed_real_lattices              51893
# original_grid_points_per_corpus  508
from fractions import Fraction
from itertools import combinations, product
from math import prod
import json
import sys
import numpy as np
from exp.tmp.audit_rescore_geo import envelope, geometry, optimizer
from exp.tmp.audit_rescore_class import Risk
from exp.tmp.audit_rescore_data import (
    ALL,
    TEST,
    OUT,
    ASR,
    load,
    save,
    lang,
    scorer,
    read_rows,
)
from exp.tmp.audit_rescore_eval import paired


def synthetic():
    rng = np.random.default_rng(171)
    trials = 5000
    for _ in range(trials):
        n = int(rng.integers(2, 5))
        r = rng.integers(0, 9, n).tolist()
        slope = rng.integers(-8, 9, n).tolist()
        cuts = {Fraction(0)}
        for i, j in combinations(range(n), 2):
            if slope[i] != slope[j]:
                q = Fraction(r[j] - r[i], slope[i] - slope[j])
                if q > 0:
                    cuts.add(q)
        ordered = sorted(cuts)
        queries = (
            ordered
            + [(x + y) / 2 for x, y in zip(ordered, ordered[1:])]
            + [ordered[-1] + 1]
        )
        first, events = envelope(r, slope)
        for x in queries:
            actual = first
            for t, j in events:
                if t < float(x):
                    actual = j
            expected = min(range(n), key=lambda j: (r[j] + x * slope[j], r[j], j))
            assert actual == expected, (r, slope, x, expected, actual)
    for _ in range(1000):

        def words():
            return rng.integers(4, size=rng.integers(5)).tolist()

        blocks = [
            [words() for _ in range(rng.integers(1, 4))]
            for _ in range(rng.integers(1, 7))
        ]
        row = dict(
            idx=list(range(len(blocks))), en={}, ref=words() + words(), blocks=blocks
        )
        score = scorer(row)
        sets = [tuple(range(len(z))) for z in blocks]
        assert optimizer(row, score)(sets) == min(score(p)[0] for p in product(*sets))
        score.cache_clear()
    return dict(pair_crossings=trials, synthetic_lattices=1000)


def real(ds):
    a = Risk(ds)
    g = a.geo
    s = load("summary.json")[ds]["geom"]
    times = np.unique(g["thresholds"])
    full = np.r_[
        s["read"],
        s["read"]
        + np.bincount(
            np.searchsorted(times, g["thresholds"]), weights=g["jumps"]
        ).cumsum(),
    ]
    assert full.min() == s["opt"]
    assert np.array_equal(full[np.searchsorted(times, a.grid, "left")], a.surface[0])
    hist = [s[k] for k in ["bayes", "opt", "sentence", "segment", "pareto", "full"]]
    parts = (-np.diff(hist)).tolist()
    assert min(parts) >= 0 and sum(parts) == hist[0] - hist[-1]
    assert np.all(g["full"] <= g["short"]) and np.all(g["short"] <= g["four"])
    # Independent enumeration of all small mixed-language lattices and all their relevant sublattices.
    checked = 0
    counts = 0
    for i, row in enumerate(read_rows(ds)):
        if row["en"]:
            continue
        n = prod(map(len, row["r"]))
        if n > 2048:
            continue
        score = scorer(row)
        axes = [geometry(*t) for t in zip(row["r"], row["l"], row["n"], strict=True)]
        for q, k in [(5, "full"), (2, "segment"), (3, "pareto")]:
            val = min(score(path)[0] for path in product(*(u[q] for u in axes)))
            assert val == g[k][i]
        checked += 1
        counts += n
        score.cache_clear()
    info = dict(grid=len(a.grid), parts=parts, brute=checked, paths=counts)
    if ds not in TEST:
        return info
    old = json.loads((ASR / f"{lang(ds)}-cal.json").read_text())
    raw = (ASR / f"calibrated-decisions-{ds}.jsonl").read_text().splitlines()
    records = [json.loads(x) for x in raw]
    assert [r["id"] for r in records] == [r["uid"] for r in read_rows(ds)]
    choice = np.array([r["asr_index"] for r in records])
    kl = np.array([r["kl"] for r in records])
    aerr = np.array([r["asr_errors"] for r in records])
    gated = np.where(
        kl > (old["budget"] if old["budget"] is not None else np.inf), aerr, g["bayes"]
    )
    assert int(gated.sum()) == old["test"][ds]["selected"]["gated"]
    c = np.load(OUT / f"control-{ds}.npz")
    v = np.load(OUT / f"evidence-{ds}.npz")
    assert np.array_equal(aerr, v["asr"])
    assert np.array_equal(c["cal"], v["edit"])
    match = c["pick"] == choice
    third = (~match) & (c["pick"] != 0)
    together = choice == 0
    assert np.all(c["pick"][together] == 0)
    info.update(
        historical=int(gated.sum()), budget=old["budget"], same=int(together.sum())
    )
    for key, m in [
        ("choose_B", (c["pick"] == 0) & (~together)),
        ("choose_A", match & (~together)),
        ("third", third),
    ]:
        info[key] = dict(n=int(m.sum()), **paired(c["cal"][m], g["bayes"][m]))
    assert sum(info[key]["diff"] for key in ["choose_B", "choose_A", "third"]) == int(
        c["cal"].sum() - g["bayes"].sum()
    )
    assert all(v[q].shape == g["bayes"].shape for q in ["asr", "edit", "mass"])
    return info


if __name__ == "__main__":
    result = synthetic()
    print(result, flush=True)
    if "--synthetic" not in sys.argv:
        for name in ALL:
            result[name] = real(name)
            print(
                name,
                result[name]["brute"],
                result[name]["parts"],
                result[name].get("third"),
                flush=True,
            )
        save("checks.json", result)
