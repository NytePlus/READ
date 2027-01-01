# Compare Brier-trained temperature, ridge and piecewise-linear calibration of NeMo scores.
# |语料|测试句|原温度|均匀|新温度|保序 Ridge|保序基函数|仅名次改序|Ridge 改序|基函数改序|
# |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
# |AISHELL2|2018|0.50010|0.58643|0.49997|0.50258|0.48265|0.55797|0.47691|0.44722|
# |Ali|11383|0.65234|0.65301|0.64909|0.62746|0.61715|0.45381|0.45037|0.41381|
# |ASRU|9399|0.72169|0.67372|0.67372|0.67369|0.67372|0.51039|0.52157|0.47467|
# |TALCS|10848|0.76222|0.71834|0.71834|0.71834|0.71834|0.60559|0.61890|0.60589|
# |AISHELL|3863|0.06810|0.59528|0.07006|0.06895|0.06833|0.06869|0.06895|0.06833|
import json
from pathlib import Path
import numpy as np
import exp.tmp.audit_aishell_metrics as am

base = am.q
old = json.loads(Path("docs/nemo-aishell.json").read_text())


def data(name, split):
    am.q = base.parent / "nemo-aishell2" if name == "AISHELL2" else base
    ds = ("AISHELL" if name == "AISHELL2" else name) + "-" + split
    s, m, _ = am.load(ds)
    ids = [
        r["id"]
        for r in map(json.loads, (am.q / f"inputs.{ds}.jsonl").open())
        if len(r["texts"]) > 1
    ]

    def group(i):
        if name.startswith("AISHELL"):
            return i.split("W")[0]
        if name == "Ali":
            return "_".join(i.split("_")[:2])
        if name == "ASRU":
            return i if split == "test" else i[:5]
        return "_".join(i.split("_")[:2])

    keep = m.sum(1) == 1
    return s[keep], m[keep], np.array([group(i) for i in ids])[keep]


def features(s, basis):
    mask = np.isfinite(s)
    k = mask.sum(1, keepdims=True)
    gap = np.where(mask, -s, 0)
    x = np.log1p(gap)
    rank = (s[:, None, :] > s[:, :, None]).sum(2) / (k - 1)
    cols = [x, rank, (s == 0) * 1.0]
    if basis:
        cols.extend(np.maximum(x - a, 0) for a in [1, 2, 3, 4, 5, 6])
        cols.extend(
            [
                x.max(1, keepdims=True) * rank,
                x.max(1, keepdims=True) * (s == 0),
                rank**2,
            ]
        )
        cols = [c * (k == j) for c in cols for j in [2, 3, 4]]
    f = np.stack(cols, 2) * mask[:, :, None]
    return (f - f.sum(1, keepdims=True) / k[:, :, None]) * mask[:, :, None]


def project(v, s, ordered):
    mask = np.isfinite(s)
    if ordered:
        # Isotonic projection via max-min formula for the sorted valid prefix.
        idx = np.argsort(-s, axis=1)
        z = np.take_along_axis(v, idx, 1)
        k = mask.sum(1)
        means = {
            (a, b): np.where(b < k, z[:, a : b + 1].mean(1), -np.inf)
            for a in range(4)
            for b in range(a, 4)
        }
        z = np.stack(
            [
                np.minimum.reduce(
                    [
                        np.maximum.reduce([means[a, b] for b in range(i, 4)])
                        for a in range(i + 1)
                    ]
                )
                for i in range(4)
            ],
            1,
        )
        v = np.take_along_axis(z, idx.argsort(1), 1)
    v = np.where(mask, v, -np.inf)
    u = -np.sort(-v, axis=1)
    theta = ((u.cumsum(1) - 1) / np.arange(1, 5)).max(1, keepdims=True)
    p = np.maximum(v - theta, 0)
    assert np.allclose(p.sum(1), 1) and not p[~mask].any()
    if ordered:
        assert not (
            (s[:, :, None] > s[:, None, :]) & (p[:, :, None] + 1e-9 < p[:, None, :])
        ).any()
    return p


def temp(s, t):
    p = np.exp(np.where(np.isfinite(s), s, 0) / t) * np.isfinite(s)
    return p / p.sum(1, keepdims=True)


def risk(p, m):
    return ((p - m) ** 2).sum(1)


def run(name):
    d, y, g = data(name, "dev")
    groups, ix = np.unique(g, return_inverse=True)
    folds = np.random.default_rng(42).permutation(len(groups))[ix] % 5
    assert len(groups) >= 5
    grid = [*np.logspace(-1, 5, 61), np.inf]
    t = min(grid, key=lambda t: risk(temp(d, t), y).mean())
    lams = np.logspace(-6, 1, 8)
    fits = {}
    for basis in [False, True]:
        f = features(d, basis)

        def fit(i):
            a = f[i].reshape(-1, f.shape[-1])
            b = y[i].ravel()
            return np.linalg.solve(
                a.T @ a
                + np.eye(a.shape[1])[None, :, :] * (i.sum() * lams[:, None, None]),
                np.broadcast_to(a.T @ b, (len(lams), a.shape[1]))[:, :, None],
            ).squeeze(-1)

        cv = np.zeros((2, len(lams)))
        for j in range(5):
            hold = folds == j
            w = fit(~hold)
            pred = f[hold] @ w.T
            for h in range(len(lams)):
                for o in [0, 1]:
                    cv[o, h] += risk(project(pred[:, :, h], d[hold], o), y[hold]).sum()
        w = fit(folds >= 0)
        for o in [0, 1]:
            h = cv[o].argmin()
            fits[("basis" if basis else "ridge") + ("_ordered" if o else "")] = (
                basis,
                o,
                w[h],
                lams[h],
                cv[o, h] / len(d),
            )
    s, m, g = data(name, "test")
    a = old[name]["metrics"]["all"]
    ref = temp(s, a["t"])
    assert np.isclose(risk(ref, m).mean(), a["scaled"]["brier"])
    p = {"old": ref, "uniform": temp(s, np.inf), "temperature": temp(s, t)}

    # Rank only, averaging over tied ranks.
    def rankmat(z):
        lo = (z[:, None, :] > z[:, :, None]).sum(2)[:, :, None]
        hi = lo + (z[:, None, :] == z[:, :, None]).sum(2)[:, :, None]
        r = np.arange(4)
        return ((r >= lo) & (r < hi)) / (hi - lo)

    rd, rs = rankmat(d), rankmat(s)
    p["rank"] = np.zeros_like(s)
    for k in [2, 3, 4]:
        i = np.isfinite(d).sum(1) == k
        j = np.isfinite(s).sum(1) == k
        freq = (rd[i][y[i]].sum(0) + (np.arange(4) < k)) / (i.sum() + k)
        p["rank"][j] = rs[j] @ freq
    assert np.allclose(p["rank"].sum(1), 1)
    out = dict(
        native_max=(s[:, 0] == 0).mean(),
        native_best=m[:, 0].mean(),
        dev=len(d),
        test=len(m),
        groups_dev=len(groups),
        T=float(t) if np.isfinite(t) else "inf",
        models={},
    )
    for key, (basis, o, w, lam, cv) in fits.items():
        p[key] = project(features(s, basis) @ w, s, o)
        out["models"][key] = dict(lam=lam, cv=cv, weights=w.tolist())
    groups, ix = np.unique(g, return_inverse=True)
    out["groups_test"] = len(groups)
    n = np.bincount(ix)
    for key, v in p.items():
        sums = np.bincount(ix, weights=risk(v, m) - risk(p["temperature"], m))
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(20):
            b = rng.integers(len(n), size=(100, len(n)))
            draws.extend(sums[b].sum(1) / n[b].sum(1))
        out["models"].setdefault(key, {}).update(
            flat=float((np.abs(v - p["uniform"]).max(1) < 1e-8).mean()),
            brier=risk(v, m).mean(),
            ci=np.quantile(draws, [0.025, 0.975]).tolist(),
            flip=float((v.max(1) > v[np.arange(len(s)), s.argmax(1)] + 1e-9).mean()),
        )
    print(
        name,
        len(groups),
        out["T"],
        [
            (
                k,
                round(v["brier"], 5),
                np.round(v["ci"], 5).tolist(),
                round(v["flip"], 3),
            )
            for k, v in out["models"].items()
        ],
        flush=True,
    )
    return out


if __name__ == "__main__":
    results = {k: run(k) for k in ["AISHELL2", "Ali", "ASRU", "TALCS", "AISHELL"]}
    (base / "ridge.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
