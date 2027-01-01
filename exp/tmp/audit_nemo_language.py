# Compare Chinese NeMo calibration in Mandarin and code-switching, holding scoring fixed.
# Split | median gap | scaled NLL | uniform NLL
# Ali-zh 58.37 0.9448 0.9472
# Ali-strict 61.08 0.9603 0.9565
# ASRU 193.80 0.9666 0.9066
# TALCS 163.94 1.1588 1.0932
import json
import re
import hashlib
import unicodedata
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from utils.normalizer import lm

root = Path(sys.argv[1])
out = Path("exp/results/nemo-ali")
data = Path("exp/results/asr4")


def pure(t):
    t = unicodedata.normalize("NFKC", t)
    return bool(re.search("[一-鿿]", t)) and all(
        "一" <= c <= "鿿" or c.isspace() or unicodedata.category(c).startswith("P")
        for c in t
    )


def load(ds):
    ali = ds in ("eval", "test")
    d = out if ali else data
    if not ali:
        p = (
            root / "data"
            if ds.endswith("test")
            else root
            / ".worktrees/table2-extend-context/exp/results/table2-extension/all-dev/data"
        )
        refs = {r["id"]: r["text"] for r in map(json.loads, (p / f"{ds}.jsonl").open())}
    scores = {}
    for p in d.glob(f"nemo.*.{ds}.jsonl"):
        for item in map(json.loads, p.open()):
            assert item["key"] not in scores
            scores[item["key"]] = item
    rows = []
    for line in (d / f"{ds}.jsonl").open():
        r = json.loads(line)
        k = len(r["texts"])
        if k < 2:
            continue
        item = scores.pop(hashlib.sha256(line.encode()).hexdigest())
        assert item["id"] == r["id"] and len(item["scores"]) == k
        ref = r["text"] if ali else refs[r["id"]]
        s = np.array(item["scores"])
        assert np.isfinite(s).all()
        e = np.array(r["errors"])
        y = e == e.min()
        g = [
            pure(ref),
            bool(re.search("[A-Za-z]", ref)),
            all(pure(t) for t in r["texts"]),
            r["units"],
            k,
            any(" " in lm(t, "zh-en") for t in r["texts"]),
            len(re.findall("[一-鿿a-zA-Z0-9]", ref)),
        ]
        rows.append(
            (
                np.pad(s - s.max(), (0, 5 - k), constant_values=-np.inf),
                np.pad(y, (0, 5 - k)),
                g,
            )
        )
    assert not scores
    return tuple(map(np.asarray, zip(*rows)))


def sub(z, ix):
    return tuple(x[ix] for x in z)


def prob(z, t):
    s, m, g = z
    a = s / t if t != np.inf else np.where(np.isfinite(s), 0.0, -np.inf)
    return a - np.logaddexp.reduce(a, axis=1)[:, None]


def loss(z, t):
    return -np.logaddexp.reduce(np.where(z[1], prob(z, t), -np.inf), axis=1)


def summary(z, t):
    s, m, g = z
    ok = m[np.arange(len(s)), s.argmax(1)]
    u = m.sum(1) == 1
    p = np.exp(prob(z, t)[u])
    conf = p.max(1)
    gap = np.max(np.where(np.isfinite(s), -s, 0), axis=1)
    return dict(
        n=len(s),
        unique=int(u.sum()),
        nll=loss(z, t).mean(),
        hit=ok.mean(),
        chance=(m.sum(1) / g[:, 4]).mean(),
        gap=np.median(gap),
        gap90=np.percentile(gap, 90),
        ece=np.abs(
            np.bincount((conf * 10).astype(int).clip(max=9), weights=conf - ok[u])
        ).sum()
        / len(p),
        brier=((p - m[u]) ** 2).sum(1).mean(),
    )


def group(stage):
    a = load("eval" if stage == "dev" else "test")
    b = load("TALCS-" + stage)
    return {
        "Ali-zh": sub(a, a[2][:, 0] == 1),
        "Ali-strict": sub(a, (a[2][:, 0] * a[2][:, 2]) == 1),
        "ASRU": load("ASRU-" + stage),
        "TALCS": b,
        "TALCS-zh": sub(b, b[2][:, 0] == 1),
        "TALCS-mix": sub(b, b[2][:, 1] == 1),
    }


def matched(z, by_chars=False):
    s, m, g = z
    cells = defaultdict(lambda: [[], []])
    for i, (zh, mix, _, n, k, space, chars) in enumerate(g):
        if zh or mix:
            cells[chars if by_chars else n, k, space][int(mix)].append(i)
    rng = np.random.default_rng(42)
    a, b = [], []
    for v, w in cells.values():
        size = min(len(v), len(w))
        a.extend(rng.choice(v, size, replace=False))
        b.extend(rng.choice(w, size, replace=False))
    gap = np.where(np.isfinite(s), -s, 0).max(1)
    return dict(
        pairs=len(a),
        zh=np.median(gap[a]),
        mixed=np.median(gap[b]),
        difference=np.median(gap[b] - gap[a]),
        fraction=(gap[b] > gap[a]).mean(),
    )


def meeting_ci(name, z, t):
    meetings = [
        r["meeting"]
        for r in map(json.loads, (out / "test.jsonl").open())
        if len(r["texts"]) > 1
        and pure(r["text"])
        and (name == "Ali-zh" or all(pure(t) for t in r["texts"]))
    ]
    delta = loss(z, t) - loss(z, np.inf)
    assert len(meetings) == len(delta)
    _, i = np.unique(meetings, return_inverse=True)
    sizes = np.bincount(i)
    totals = np.bincount(i, weights=delta)
    choices = np.random.default_rng(42).integers(
        0, len(sizes), size=(10000, len(sizes))
    )
    draws = totals[choices].sum(1) / sizes[choices].sum(1)
    return dict(
        delta=delta.mean(),
        interval=np.percentile(draws, [2.5, 97.5]).tolist(),
        meetings=len(sizes),
    )


if __name__ == "__main__":
    dev = group("dev")
    result = {}
    for name, z in dev.items():
        grid = np.logspace(-1, 3, 81)
        t = min(grid, key=lambda t: loss(z, t).mean())
        result[name] = dict(
            t=t,
            curve={
                str(k): loss(z, k).mean()
                for k in [1, 10, 100, 500, 1000, 10000, 1e6, np.inf]
            },
            dev=summary(z, t),
        )
        print(name, t, result[name]["curve"], flush=True)
    if len(sys.argv) > 2:
        sys.exit()
    test = group("test")
    for name, z in test.items():
        r = result[name]
        for key, t in [("raw", 1), ("scaled", r["t"]), ("uniform", np.inf)]:
            r[key] = summary(z, t)
        if name.startswith("Ali-"):
            r["meeting_bootstrap"] = meeting_ci(name, z, r["t"])
        print(name, r["scaled"], flush=True)
    result["matched"] = matched(test["TALCS"])
    result["matched_chars"] = matched(test["TALCS"], True)
    print(result["matched"])
    (out / "report.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
