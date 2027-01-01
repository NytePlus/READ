# Audit NeMo score ranks, group splits and the lower bound for order-preserving calibration.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Multi | Unique | Top ECE lower bound
# AISHELL2 | 2506 | 2018 | 0.00000
# Ali | 14801 | 11383 | 0.25272
# ASRU | 16131 | 9399 | 0.29010
# TALCS | 14835 | 10848 | 0.26341
# AISHELL | 4490 | 3863 | 0.00000
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np


OUT = Path("exp/results/nemo-course")
NAMES = ["AISHELL2", "Ali", "ASRU", "TALCS", "AISHELL"]
BASE = Path("exp/results/nemo-aishell")
SEED = 42
R = np.arange(4)
TOP = np.tril(np.ones((4, 4))) / np.arange(1, 5)[:, None]


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    )
    tmp.replace(p)


def load(p):
    return json.loads(Path(p).read_text())


def group(name, split, i):
    if name.startswith("AISHELL"):
        return i.split("W")[0]
    if name == "ASRU":
        return i if split == "test" else i[:5]
    return "_".join(i.split("_")[:2])


def tie_avg(v, s):
    # Predictions must agree within a block of identical scores, even at the cutoff.
    eq = s[:, :, None] == s[:, None, :]
    return (eq * v[:, None, :]).sum(2) / eq.sum(2)


def proj(v, s):
    # Least squares projection onto sorted distributions with zero mass on padding.
    # Valid rows already sum to one; averaging tied blocks preserves monotonicity.
    k = np.isfinite(s).sum(1)
    av = {
        (i, j): np.where(k > j, v[:, i : j + 1].mean(1), -np.inf)
        for i in R
        for j in range(i, 4)
    }
    p = np.stack(
        [
            np.minimum.reduce(
                [
                    np.maximum.reduce([av[i, j] for j in range(h, 4)])
                    for i in range(h + 1)
                ]
            )
            for h in R
        ],
        1,
    )
    u = np.maximum(p - ((p.cumsum(1) - 1) / (1 + R)).max(1, keepdims=True), 0)
    return tie_avg(u, s)


def oracle(y, s):
    return proj(tie_avg(y, s), s)


def temperature(s, t):
    p = np.exp(np.where(np.isfinite(s), s, 0) / t) * np.isfinite(s)
    return p / p.sum(1, keepdims=True)


def loss(p, y):
    return ((p - y) ** 2).sum(1)


def check(p, s, y=None):
    assert p.shape == s.shape and np.isfinite(p).all()
    assert p.min() >= -1e-9 and np.max(np.abs(p.sum(1) - 1)) < 1e-6
    assert not p[~np.isfinite(s)].any()
    assert np.max(np.diff(p, axis=1)) < 1e-7
    assert np.allclose(p, tie_avg(p, s), atol=1e-7)
    if y is not None:
        assert (loss(p, y) >= loss(oracle(y, s), y) - 2e-7).all()


def scores(p, y):
    # Fractional credit when the reference has more than one minimizer.
    hit = y[:, 0]
    bins = np.minimum(9, (10 * p[:, 0]).astype(int))
    counts = np.bincount(bins, minlength=10)
    sums = np.bincount(bins, weights=p[:, 0] - hit, minlength=10)
    return dict(
        bs=loss(p, y).mean(),
        top=p[:, 0].mean(),
        ece=np.abs(sums).sum() / len(y),
        top_bs=np.square(p[:, 0] - hit).mean(),
        bins=counts.tolist(),
        residual=sums.tolist(),
    )


def make(name, split):
    from exp.tmp import audit_aishell_metrics as am

    am.q = BASE.parent / "nemo-aishell2" if name == "AISHELL2" else BASE
    ds = ("AISHELL" if name == "AISHELL2" else name) + "-" + split
    s, m, g = am.load(ds)
    ids = []
    features = []
    audio = []
    for line in (am.q / f"inputs.{ds}.jsonl").open():
        r = json.loads(line)
        if len(r["texts"]) <= 1:
            continue
        ids.append(r["id"])
        audio.append((r["audio"], r.get("start"), r.get("stop")))

        # Only candidate text, no reference, no speaker IDs or ASR system IDs.
        def describe(t):
            t = "".join(t.split())
            return [
                np.log1p(len(t)),
                len(re.findall("[A-Za-z]", t)) / max(len(t), 1),
                int(not t),
            ]

        features.append(
            [describe(t) for t in r["texts"]] + [[0, 0, 0]] * (4 - len(r["texts"]))
        )
    assert len(set(ids)) == len(ids) == len(s)
    groups = np.array([group(name, split, i) for i in ids])
    y = m / m.sum(1, keepdims=True)
    o = np.argsort(-s, kind="stable")
    rawtop = s[:, 0] == 0
    s, y = [np.take_along_axis(a, o, 1) for a in [s, y]]
    f = np.take_along_axis(np.array(features, dtype=float), o[:, :, None], 1)
    # Equal-score text summaries use a block average instead of the pre-sort position.
    for j in range(3):
        f[:, :, j] = tie_avg(f[:, :, j], s)
    assert (s[:, 0] == 0).all() and (
        np.diff(np.where(np.isfinite(s), s, -1e100)) <= 0
    ).all()
    assert (g[:, 4] == np.isfinite(s).sum(1)).all()
    assert (y.sum(1) == 1).all() and not y[~np.isfinite(s)].any()
    stats = dict(
        groups=int(len(set(groups))),
        N=len(y),
        unique=int((y.max(1) == 1).sum()),
        has_score_tie=int(
            ((s[:, 1:] == s[:, :-1]) & np.isfinite(s[:, 1:])).any(1).sum()
        ),
        top_tie=int((s[:, 1] == 0).sum()),
        sha256=hashlib.sha256(
            s.tobytes() + y.tobytes() + f.tobytes() + groups.tobytes()
        ).hexdigest(),
    )
    if split == "test":
        old = load("docs/nemo-ridge.json")[name]
        keep = y.max(1) == 1
        assert keep.sum() == old["test"] and np.isclose(
            rawtop[keep].mean(), old["native_max"]
        )
        assert np.isclose(
            loss(temperature(s[keep], np.inf), y[keep]).mean(),
            old["models"]["uniform"]["brier"],
        )
    np.savez_compressed(
        OUT / f"{name}-{split}.npz", s=s, y=y, g=groups, f=f, zh=g[:, 0].astype(bool)
    )
    return stats, set(ids), set(audio), set(groups)


def data(name, split, mode="unique"):
    with np.load(OUT / f"{name}-{split}.npz") as z:
        keep = z["y"].max(1) == 1 if mode == "unique" else np.ones(len(z["s"]), bool)
        return {k: z[k][keep] for k in z.files}


def folds(d):
    groups, ix = np.unique(d["g"], return_inverse=True)
    assert len(groups) >= 5
    v = np.random.default_rng(SEED).permutation(len(groups))[ix] % 5
    assert len(np.unique(v)) == 5
    return v


def subset(d, i):
    return {k: v[i] for k, v in d.items()}


def bound(d):
    s, y = d["s"], d["y"]
    u = temperature(s, np.inf)
    q = oracle(y, s)
    check(q, s)
    k = np.isfinite(s).sum(1)
    winner = y.argmax(1)
    un = (y.max(1) == 1) & ~((s[:, 1:] == s[:, :-1]) & np.isfinite(s[:, 1:])).any(1)
    assert np.allclose(q[un], TOP[winner[un]])

    def conditional(i):
        if not i.any():
            return {}
        return dict(
            n=int(i.sum()),
            win=y[i, 0].mean(),
            u=u[i, 0].mean(),
            floor=max(0.0, u[i, 0].mean() - y[i, 0].mean()),
            bs_u=loss(u[i], y[i]).mean(),
            bs_floor=loss(q[i], y[i]).mean(),
            rank=y[i].mean(0).tolist(),
        )

    return dict(
        overall=conditional(k >= 2),
        by_k={str(j): conditional(k == j) for j in (2, 3, 4)},
        by_ref={"zh": conditional(d["zh"]), "other": conditional(~d["zh"])},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in NAMES:
        dev, a, b, c = make(name, "dev")
        test, e, f, h = make(name, "test")
        overlaps = dict(ids=len(a & e), recordings=len(b & f), groups=len(c & h))
        print(name, dev, test, overlaps, flush=True)
        assert not (a & e or b & f)
        item = dict(dev=dev, test=test, overlap=overlaps)
        for mode in ["unique", "all"]:
            train = data(name, "dev", mode)
            print(mode, np.bincount(folds(train)), flush=True)
            item[mode] = bound(data(name, "test", mode))
        report[name] = item
    save(OUT / "data.json", report)


if __name__ == "__main__":
    main()
