"""Table 2 utterance-level ASR ensemble vs REFLECT."""

import argparse
import json
import hashlib
from pathlib import Path

import editdistance
import numpy as np

from exp.table2_kl_aligned import GROUPS, BUDGETS, fit_lambda, lines, paths, prepare
from utils.normalizer import lm, wer

SYSTEMS = ("large-v3", "medium", "nemo", "omni")


def manifest(root, ds, dev, lang, weight):
    ref, shards, _, _ = paths(root, ds, dev)
    raw, refs = lines(shards), lines([ref])
    batch = prepare(root, ds, dev, lang, weight)
    gate = batch.gate
    energies = gate.r + gate.l
    picks = energies.argmin(1)
    for uid, truth, parts, indices, lo, hi in batch.utts:
        mapping = []
        for row, j in enumerate(indices, lo):
            keys = [lm(t, lang) for t in batch.texts[row]]
            mapping.append(
                [keys.index(lm(t, lang)) for t in raw[uid]["segments"][j]["texts"]]
            )
        best = tuple(picks[lo:hi])
        candidates = dict.fromkeys([best, *zip(*mapping)])
        costs = {}
        for path in candidates:
            chosen = parts.copy()
            for k, j in enumerate(indices):
                chosen[j] = batch.texts[lo + k][path[k]]
            text = " ".join(filter(None, chosen))
            cost = sum(energies[lo + k, v] for k, v in enumerate(path))
            costs[text] = min(cost, costs.get(text, np.inf))
        yield dict(
            id=uid,
            ds=ds,
            lang=lang,
            weight=weight,
            audio=str(root / "data" / refs[uid]["audio"]),
            texts=list(costs),
            reflect=list(costs.values()),
            units=len(truth),
            errors=[editdistance.eval(truth, wer(t, lang)) for t in costs],
        )


def build(root, out):
    out.mkdir(parents=True, exist_ok=True)
    for lang, (dev, test) in GROUPS.items():
        weight, expected, _ = fit_lambda(root, dev)
        total = 0
        for ds in dev + test:
            rows = list(manifest(root, ds, ds in dev, lang, weight))
            print(ds, len(rows), sum(len(r["texts"]) > 1 for r in rows), flush=True)
            if ds in dev:
                total += sum(r["errors"][0] for r in rows)
            with (out / f"{ds}.jsonl").open("w") as f:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
        if total != expected:
            raise RuntimeError("Bayes mismatch")


def decision(scores, costs):
    scores = np.asarray(scores, dtype=np.float64)
    costs = np.asarray(costs, dtype=np.float64)
    if (
        scores.shape != (4, len(costs))
        or not np.isfinite(scores).all()
        or not np.isfinite(costs).all()
    ):
        raise ValueError("Need four complete finite score vectors")
    a = scores.mean(axis=0)
    logp = a - np.logaddexp.reduce(a)
    logq = -costs - np.logaddexp.reduce(-costs)
    kl = max(0.0, float(np.dot(np.exp(logp), logp - logq)))
    return kl, int(a.argmax()), int(costs.argmin())


def load_scores(out, ds):
    tables = {}
    for name in SYSTEMS:
        tables[name] = {}
        pattern = f"{name}.*.{ds}.jsonl"
        for path in [*out.glob(pattern), *(out / "packs").glob(pattern)]:
            for item in map(json.loads, path.open()):
                key = item["key"]
                if key in tables[name]:
                    raise ValueError(f"Duplicate {name} {key}")
                tables[name][key] = item["scores"]
    return tables


def temperatures(out, dev):
    """Minimize negative log mass on all minimum-edit candidates per ASR."""
    scores, targets = [], []
    for ds in dev:
        tables = load_scores(out, ds)
        with (out / f"{ds}.jsonl").open() as f:
            for line in f:
                errors = np.array(json.loads(line)["errors"])
                if errors.min() == errors.max():
                    continue
                key = hashlib.sha256(line.encode()).hexdigest()
                x = np.array([tables[m][key] for m in SYSTEMS])
                scores.append(
                    np.pad(x, ((0, 0), (0, 5 - len(errors))), constant_values=-np.inf)
                )
                targets.append(np.pad(errors == errors.min(), (0, 5 - len(errors))))
    x = np.asarray(scores)
    x -= x.max(axis=-1, keepdims=True)
    mask = np.asarray(targets)
    grid = np.logspace(-1, 3, 81)

    def loss(z):
        return (
            np.logaddexp.reduce(z, axis=1)
            - np.logaddexp.reduce(np.where(mask, z, -np.inf), axis=1)
        ).sum()

    return np.array(
        [min(grid, key=lambda t: loss(model / t)) for model in x.transpose(1, 0, 2)]
    )


def collect(out, ds, temp=None):
    tables = load_scores(out, ds)
    records, details = [], []
    for line in (out / f"{ds}.jsonl").open():
        row = json.loads(line)
        if len(row["texts"]) == 1:
            d, a, b = 0.0, 0, 0
        else:
            key = hashlib.sha256(line.encode()).hexdigest()
            scores = np.array([tables[name][key] for name in SYSTEMS])
            if temp is not None:
                scores = scores / temp[:, None]
            # Break ASR ties lexically, independently of the REFLECT ordering.
            order = np.argsort(row["texts"])
            d, idx, _ = decision(scores[:, order], np.asarray(row["reflect"])[order])
            a, b = int(order[idx]), int(np.argmin(row["reflect"]))
            if b != 0:
                raise ValueError("Bayes path mismatch")
        details.append(
            dict(
                id=row["id"],
                kl=d,
                asr_index=a,
                bayes_index=b,
                asr_errors=row["errors"][a],
                bayes_errors=row["errors"][b],
            )
        )
        records.append(
            (d, row["errors"][a], row["errors"][b], row["units"], int(a != b))
        )
    prefix = "calibrated-" if temp is not None else ""
    with (out / f"{prefix}decisions-{ds}.jsonl").open("w") as f:
        for detail in details:
            print(json.dumps(detail, allow_nan=False), file=f)
    return np.array(records).T


def summary(data, budget):
    kl, asr, bayes, units, changed = data
    off = kl > budget
    delta = np.where(off, asr - bayes, 0)
    return dict(
        n=len(kl),
        units=int(units.sum()),
        asr=int(asr.sum()),
        bayes=int(bayes.sum()),
        gated=int(bayes.sum() + delta.sum()),
        off=int(off.sum()),
        changes=int(changed[off].sum()),
        helped=int((delta < 0).sum()),
        hurt=int((delta > 0).sum()),
        saved_errors=int(-delta[delta < 0].sum()),
        added_errors=int(delta[delta > 0].sum()),
        kl_p50_p90_p99=np.percentile(kl, [50, 90, 99]).tolist(),
    )


def evaluate(out, lang, calibrate=False):
    dev, test = GROUPS[lang]
    temp = temperatures(out, dev) if calibrate else None
    data = np.hstack([collect(out, ds, temp) for ds in dev])
    curve = [
        (b, summary(data, b)["gated"]) for b in (*BUDGETS, 150.0, 200.0, 500.0, np.inf)
    ]
    budget = min(curve, key=lambda x: (x[1], -x[0]))[0]
    # Diagnostic only: first finite minimum, even if inactive on dev.
    finite = min(curve[:-1], key=lambda x: (x[1], x[0]))[0]
    result = dict(
        temperatures=None if temp is None else dict(zip(SYSTEMS, temp.tolist())),
        dev=summary(data, budget),
        dev_finite=summary(data, finite),
        dev_diagnostic_10=summary(data, 10.0),
        budget=budget if np.isfinite(budget) else None,
        finite=finite,
        grid=curve[:-1],
        test={},
    )
    for ds in test:
        x = collect(out, ds, temp)
        result["test"][ds] = dict(
            selected=summary(x, budget),
            finite=summary(x, finite),
            diagnostic_10=summary(x, 10.0),
        )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", *GROUPS])
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    if args.action == "build":
        build(args.root, args.out)
    else:
        evaluate(args.out, args.action, args.calibrate)
