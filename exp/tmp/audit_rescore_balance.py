# Separate loss of TALCS development mass from ID isolation using equal-size random subsets and weight restoration.
# TALCS-test   grouped  random_median
# downsampled  30189    30061
# restored     29225    29185.5
from functools import lru_cache
import numpy as np
from exp.tmp.audit_rescore_transfer import data, MIX, TARGET, beta, curve
from exp.tmp.audit_rescore_isolate import records
from exp.tmp.audit_rescore_data import OUT, load, save
from exp.tmp.audit_rescore_eval import paired


@lru_cache(maxsize=32)
def bank(w):
    arr = np.asarray(w)
    a, b = MIX
    return curve(data(a), arr).sum(1), curve(data(b), arr), curve(data(TARGET[1]), arr)


def main(B=100):
    dev1, dev2 = MIX
    target = TARGET[1]
    pa = np.load(OUT / f"profile-{dev1}.npz")["profile"].sum(0)
    pb = np.load(OUT / f"profile-{dev2}.npz")["profile"]
    units = data(dev2)["units"]
    g, h = [records(ds)[0] for ds in [dev2, target]]
    ids = np.array([(v[1], v[3]) for v in g + h])
    keys, ix = np.unique(ids.ravel(), return_inverse=True)
    fold = (np.random.default_rng(371).permutation(len(keys)) % 5)[ix].reshape(-1, 2)
    tr, ts = fold[: len(g)], np.sort(fold[len(g) :], axis=1)
    rng = np.random.default_rng(324)
    base = np.load(OUT / "isolate.npz")["five_SS"]
    out = {}
    predictions = {}
    for label in ["reduced", "restored"]:
        out[label] = np.zeros(B + 1, dtype=int)
        predictions[label] = np.zeros(len(h), dtype=int)
    for report in load("isolate.json")["folds"]:
        pair = report["fold"]
        test = (ts == pair).all(1)
        keep = ~np.isin(tr, pair).any(1)
        for j in (5, 6):
            hold = {h[k][j] for k in np.flatnonzero(test)}
            keep &= np.array([r[j] not in hold for r in g])
        assert keep.sum() == report["dev_rows"] and test.sum() == report["n"]
        rows = np.stack([keep, *[rng.permutation(keep) for _ in range(B)]]).astype(
            float
        )
        p = (rows @ pb.reshape(len(pb), -1)).reshape(B + 1, *pb.shape[1:])
        for label in out:
            tw = len(g) / keep.sum() if label == "restored" else 1.0
            ew = units.sum() / (rows @ units) if label == "restored" else np.ones(B + 1)
            w = beta(pa + tw * p)
            conf, idx = np.unique(w, axis=0, return_inverse=True)
            for j, scale in enumerate(conf):
                m = idx == j
                a, b, c = bank(tuple(scale))
                loss = a + (rows[m] @ b.T) * ew[m, None]
                ix = loss.argmin(1)
                out[label][m] += c[:, test].sum(1)[ix]
                if m[0]:
                    predictions[label][test] = c[ix[0], test]
    assert np.array_equal(base, predictions["reduced"])
    summary = dict(replicates=B)
    for key, v in out.items():
        assert v[0] == predictions[key].sum()
        summary[key] = dict(
            grouped=int(v[0]),
            random=np.quantile(v[1:], [0.025, 0.5, 0.975]).tolist(),
            mean=float(v[1:].mean()),
            individual=paired(predictions[key], data(target)["B"]),
        )
    np.savez_compressed(OUT / "balance.npz", **predictions)
    print(summary, flush=True)
    save("balance.json", summary)


if __name__ == "__main__":
    main()
