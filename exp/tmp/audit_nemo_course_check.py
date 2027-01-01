# Check the analytic bounds against independent constrained optimization and replay the saved forecasts.
# Check | Passed
# Projections | 120
# Models | 129
# Replayed arrays | 710
# Forecast rows | 6409454
import argparse
import numpy as np
from scipy.optimize import minimize
import torch
from exp.tmp.audit_nemo_course_data import (
    NAMES,
    OUT,
    data,
    SEED,
    load,
    check,
    proj,
    tie_avg,
    oracle,
    temperature,
    loss,
    TOP,
)
from exp.tmp.audit_nemo_course_models import classic
from exp.tmp.audit_nemo_course_neural import input_tensor, Head, Denoise, infer, ARCH
from exp.tmp.audit_nemo_course_run import inputs


def unit(synthetic_only=False):
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    count = 0
    for k in [2, 3, 4]:
        for tie in [0, 1]:
            for _ in range(20):
                raw = rng.normal(size=4)
                s = np.where(np.arange(4) < k, -np.arange(4), -np.inf).astype(float)
                if tie:
                    j = rng.integers(k - 1)
                    s[j] = s[j + 1]
                z = proj(tie_avg(raw[None], s[None]), s[None])[0]
                # Convex hull of the permissible uniform prefixes.
                mask = np.r_[s[: k - 1] > s[1:k], True]
                a = TOP[:k][mask]
                v = minimize(
                    lambda w: np.square(w @ a - raw).sum(),
                    np.ones(len(a)) / len(a),
                    method="SLSQP",
                    constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                    bounds=[(0, 1)] * len(a),
                    options={"ftol": 1e-12},
                )
                assert v.success and np.allclose(v.x @ a, z, atol=3e-6)
                count += 1
        for j in range(k):
            s = np.where(np.arange(4) < k, -np.arange(4), -np.inf)[None]
            y = np.eye(4)[j : j + 1]
            p = oracle(y, s)
            assert np.isclose(loss(p, y)[0], 1 - 1 / (j + 1))
            assert np.allclose(p, TOP[j])
    n = 300
    s = -np.sort(np.abs(rng.normal(size=(n, 4))), 1)
    s[:, 0] = 0.0
    k = rng.integers(2, 5, n)
    s[np.arange(4) >= k[:, None]] = -np.inf
    s[:10, 1] = 0.0
    y = np.eye(4)[rng.integers(k)]
    f = rng.uniform(size=(n, 4, 3)) * np.isfinite(s)[:, :, None]
    d = dict(s=s, y=y, f=f)
    b = inputs(d)
    assert list(b) == ["s", "f"]
    nr = 0
    for extra in (False, True):
        for p, _ in classic(d, b, extra).values():
            check(p, s, y)
            nr += 1
        t = input_tensor(b, extra)
        for model in [Head(m, t.shape[2]).eval() for m in ARCH] + [
            Denoise(t.shape[2]).eval()
        ]:
            p = infer(model, t, s)
            idx = rng.permutation(n)
            pp = infer(model, t[idx], s[idx])
            check(p, s, y)
            assert np.allclose(p[idx], pp, atol=1e-6)
            nr += 1
    print("Projection comparisons", count, "model checks", nr)
    if synthetic_only:
        return
    for name in NAMES:
        b = data(name, "test")
        old = load("docs/nemo-ridge.json")[name]
        temp = float(old["T"])
        assert np.isclose(
            loss(temperature(b["s"], temp), b["y"]).mean(),
            old["models"]["temperature"]["brier"],
        )
        a = load(OUT / f"classic-unique-{name}-0-42.json")
        assert np.isclose(
            a["basis"]["bs"], old["models"]["basis_ordered"]["brier"], atol=1e-7
        )
    print("Temperature and ordered basis replicated on five corpora")


def replay():
    count = rows = 0
    for mode in ["unique", "all"]:
        for n in NAMES:
            d = data(n, "test", mode)
            s, y = d["s"], d["y"]
            lo = loss(oracle(y, s), y)
            tags = [f"order-{mode}-{n}"]
            for kind in ["classic", "neural", "diffusion"]:
                for extra in [0, 1]:
                    for seed in [42] if kind == "classic" else [42, 73, 181]:
                        tags.append(f"{kind}-{mode}-{n}-{extra}-{seed}")
            for tag in tags:
                r = load(OUT / f"{tag}.json")
                with np.load(OUT / f"{tag}.npz") as w:
                    assert set(r) == set(w.files)
                    for m, row in r.items():
                        p = w[m]
                        check(p, s)
                        err = loss(p, y)
                        assert np.all(err >= lo - 2e-7)
                        assert np.isclose(err.mean(), row["bs"])
                        assert min(row["grid"].values()) == row["cv"]
                        count += 1
                        rows += len(y)
    print("Replayed", count, "forecast arrays,", rows, "rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    a = parser.parse_args()
    unit(a.synthetic_only)
    if a.replay:
        replay()
