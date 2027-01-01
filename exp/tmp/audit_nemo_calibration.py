# Diagnose temperature scaling for the cached NeMo candidate scores by language and split.
# Split | original NLL | scaled NLL | uniform NLL
# LS-clean 1.3460 0.4980 0.6200
# LS-other 2.1982 0.6846 0.7781
# ASRU 162.7717 0.9666 0.9066
# TALCS 196.8047 1.1588 1.0932
import numpy as np
import json
import re
import sys
import hashlib
from pathlib import Path
from utils.normalizer import lm

d = Path("exp/results/asr4")
root = Path(sys.argv[1])
v = json.loads((d / "labels.json").read_text())


def get(ds):
    scores = {
        i["key"]: i
        for p in d.glob(f"nemo.*.{ds}.jsonl")
        for i in map(json.loads, p.open())
    }
    p = root / "data"
    if ds.endswith("-dev"):
        p = (
            root
            / ".worktrees/table2-extend-context/exp/results/table2-extension/all-dev/data"
        )
    refs = {r["id"]: r["text"] for r in map(json.loads, (p / f"{ds}.jsonl").open())}
    rows = []
    for line in (d / f"{ds}.jsonl").open():
        r = json.loads(line)
        if len(r["texts"]) < 2:
            continue
        it = scores.pop(hashlib.sha256(line.encode()).hexdigest())
        assert it["id"] == r["id"]
        x = np.array(it["scores"])
        e = np.array(r["errors"])
        m = e == e.min()
        ref = refs[r["id"]]
        ts = [lm(t, "zh-en").upper() for t in r["texts"]]
        latin = bool(re.search("[a-zA-Z]", ref))
        spaces = any(" " in s for s in ts)
        oov = any(c not in v for t in ts for c in t)
        pad = 5 - len(e)
        rows.append(
            [
                np.pad(x - x.max(), (0, pad), constant_values=-np.inf),
                np.pad(m, (0, pad)),
                [latin, spaces, oov],
            ]
        )
    assert not scores
    return tuple(map(np.array, zip(*rows)))


def metrics(z, t):
    s, m, g = z
    y = s / t if t != np.inf else np.where(np.isfinite(s), 0.0, -np.inf)
    logp = y - np.logaddexp.reduce(y, axis=1)[:, None]
    nll = -np.logaddexp.reduce(np.where(m, logp, -np.inf), axis=1).mean()
    u = m.sum(1) == 1
    p = np.exp(logp[u])
    ok = m[u][np.arange(len(p)), s[u].argmax(1)]
    conf = p.max(1)
    ece = np.abs(
        np.bincount(np.minimum(9, (conf * 10).astype(int)), weights=conf - ok)
    ).sum() / len(p)
    return [nll, ok.mean(), conf.mean(), ece, ((p - m[u]) ** 2).sum(1).mean()]


def report(label, z, temps):
    s, m, g = z
    print(label, len(s), int((m.sum(1) == 1).sum()), g.mean(0).round(3))
    for t in temps:
        print(t, np.round(metrics(z, t), 5))


def pool(*zs):
    return tuple(map(np.concatenate, zip(*zs)))


def sub(z, mask):
    return tuple(a[mask] for a in z)


if __name__ == "__main__":
    for ds in ("LS-dev-clean", "LS-clean", "LS-other"):
        report(ds, get(ds), [1, 10, np.inf])
    for stage in ["dev", "test"]:
        a, b = [get(k + "-" + stage) for k in ("ASRU", "TALCS")]
        z = pool(a, b)
        report(stage, z, [1, 10, 100, 500, 1000, 2000, 10000, 1e6, np.inf])
        for name, w in zip(["asru", "talcs"], [a, b]):
            report(name, w, [1, 1000, np.inf])
            for tag, mask in zip(
                ["latin", "noLatin", "clean"], [w[2][:, 0], ~w[2][:, 0], ~w[2].any(1)]
            ):
                if mask.sum() > 30:
                    report(tag, sub(w, mask), [1, 1000, np.inf])
