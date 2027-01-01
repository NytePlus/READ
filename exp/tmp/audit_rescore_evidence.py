# Hold the scored shortlist fixed to distinguish global temperature, loss choice and new acoustic evidence.
# dataset     B      pure_ASR  joint_ERM  joint_mass
# LS-clean    814    799       756        756
# LS-other    1648   1580      1477       1477
# ASRU-test   14636  16379     13766      13766
# TALCS-test  30189  48659     29186      29186
import hashlib
import json
import numpy as np
from exp.asr_gate import load_scores, SYSTEMS
from exp.tmp.audit_rescore_data import ASR, OUT, save, load, GROUPS

WEIGHTS = np.r_[0.0, 2.0 ** np.arange(-8.0, 8.01, 0.5), np.inf]
TEMPS = 10.0 ** np.linspace(-2, 5, 71)


def features(ds, temp):
    tables = load_scores(ASR, ds)
    scores = []
    keys = []
    with (ASR / f"{ds}.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            n = len(r["texts"])
            assert 1 <= n <= 5
            if n == 1:
                x = np.zeros((4, 1))
            else:
                digest = hashlib.sha256(line.encode()).hexdigest()
                x = np.asarray([tables[k].pop(digest) for k in SYSTEMS])
            assert x.shape == (4, n) and np.isfinite(x).all()
            # Center within the utterance. Ties use Bayes first for finite weights.
            fscore = -np.asarray(r["reflect"])
            assert fscore.argmax() == 0
            z = np.stack([fscore, (x / temp[:, None]).mean(0), x.mean(0)])
            order = np.argsort(r["texts"])
            calibrated = order[np.argmax(z[1, order])]
            raw = order[np.argmax(z[2, order])]
            keys.append((calibrated, raw))
            scores.append(
                np.pad(
                    np.vstack([z - z.max(1, keepdims=True), r["errors"]]),
                    ((0, 0), (0, 5 - n)),
                    constant_values=-np.inf,
                )
            )
    assert not any(tables.values())
    z = np.stack(scores)
    g = np.load(OUT / f"geometry-{ds}.npz")
    e = np.where(np.isfinite(z[:, 3]), z[:, 3], np.inf)
    assert np.array_equal(e[:, 0], g["bayes"])
    assert np.array_equal(e.min(1), g["short"])
    return z[:, 0], z[:, 1], e, np.array(keys)


def forecast(b, a, t):
    if t == 0:
        return b
    if not np.isfinite(t):
        return a
    return (b + t * a) / (1 + t)


def risks(x):
    b, a, e, k = x
    rows = np.arange(len(b))
    return np.asarray(
        [
            e[rows, forecast(b, a, v).argmax(1) if np.isfinite(v) else k[:, 0]]
            for v in WEIGHTS
        ],
        dtype=int,
    )


def fit(x):
    b, a, e, k = x
    err = risks(x).sum(1)
    n = len(b)
    mask = e == e.min(1, keepdims=True)

    def loss(z, t):
        v = z / t
        return (
            np.logaddexp.reduce(v, axis=1)
            - np.logaddexp.reduce(np.where(mask, v, -np.inf), axis=1)
        ).sum() / n

    curve = np.array([[loss(forecast(b, a, v), t) for t in TEMPS] for v in WEIGHTS])
    idx = int(err.argmin())
    j = int(curve.min(1).argmin())
    best = curve.argmin(1)
    return dict(
        by_edit=idx,
        by_mass=j,
        alpha=[float(x) if np.isfinite(x) else "ASR" for x in WEIGHTS],
        T=TEMPS[best].tolist(),
        dev_errors=err.tolist(),
        dev_mass=curve.min(1).tolist(),
    )


def summarize(x, params, ds):
    b, a, e, k = x
    er = risks(x)
    ids = dict(
        bayes=0, asr=len(WEIGHTS) - 1, edit=params["by_edit"], mass=params["by_mass"]
    )
    held = {}
    for key, i in ids.items():
        s = forecast(b, a, WEIGHTS[i])
        t = params["T"][i]
        mask = e == e.min(1, keepdims=True)

        def loss(v):
            return float(
                (
                    np.logaddexp.reduce(v, axis=1)
                    - np.logaddexp.reduce(np.where(mask, v, -np.inf), axis=1)
                ).mean()
            )

        assert np.array_equal(s.argmax(1), (s / t).argmax(1))
        held[key] = dict(
            errors=int(er[i].sum()), nll=loss(s / t), raw_nll=loss(s), index=i
        )
    saved = {k: er[j] for k, j in ids.items()}
    saved.update(
        raw_asr=e[np.arange(len(e)), k[:, 1]].astype(int),
        grid_oracle=er.min(0),
        pair_oracle=np.minimum(er[0], er[-1]),
    )
    post = forecast(b, a, WEIGHTS[ids["edit"]])
    saved["changed"] = (
        post.argmax(1) != 0 if np.isfinite(WEIGHTS[ids["edit"]]) else k[:, 0] != 0
    )
    np.savez_compressed(OUT / f"evidence-{ds}.npz", **saved)
    return held


def main():
    out = {}
    for lg, (dev, test) in GROUPS.items():
        old = json.loads((ASR / f"{lg}-cal.json").read_text())
        temp = np.array([old["temperatures"][m] for m in SYSTEMS])
        x = {n: features(n, temp) for n in dev + test}
        combined = tuple(
            np.concatenate(rows, axis=0)
            for rows in zip(*(x[n] for n in dev), strict=True)
        )
        p = fit(combined)
        p["thermo"] = old["temperatures"]
        p["sets"] = {}
        for n in dev + test:
            v = summarize(x[n], p, n)
            assert v["bayes"]["errors"] == load(f"geo-{n}.json")["bayes"]
            if n in test:
                assert v["asr"]["errors"] == old["test"][n]["selected"]["asr"]
            p["sets"][n] = v
            print(
                n,
                p["alpha"][p["by_edit"]],
                p["alpha"][p["by_mass"]],
                [(k, s["errors"], round(s["nll"], 4)) for k, s in v.items()],
                flush=True,
            )
        out[lg] = p
    save("evidence.json", out)


if __name__ == "__main__":
    main()
