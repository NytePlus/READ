"""Dev-only calibration of acoustic, marginal and contextual evidence on LS-clean."""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer



def load(root, split, tokenizer):
    from exp.data import load_nbest_bundle, rows_at

    run = root / "exp/results/reflect-full"
    items = load_nbest_bundle(run, split, root / "data", lm_stage="lm_qwen25_7b",
                              read_stage="read_norm")
    marginal = rows_at(run, "lm_branch_7b", split)
    n = len(items)
    shape = (n, max(len(x["texts"]) for x in items))
    read, ctx, prior, errors = np.zeros((4, *shape))
    lengths = np.ones(shape)
    valid = np.zeros(shape, dtype=bool)
    active = 0
    for i, item in enumerate(items):
        uid = item["id"]
        texts = item["texts"]
        k = len(texts)
        valid[i, :k] = True
        read[i, :k] = item["read"]
        ctx[i, :k] = item["lm"]
        errors[i, :k] = item["edits"]
        lengths[i, :k] = [max(1, len(tokenizer.encode(t, add_special_tokens=False).ids))
                          for t in texts]
        # k0 is cached only when a non-base candidate can pass the gate.
        if any(r <= item["read"][0] for r in item["read"][1:]):
            active += 1
            values = marginal[uid]["k0"]
            if len(values) != k:
                raise ValueError(f"{uid}: invalid marginal cache")
            prior[i, :k] = values
            if uid.endswith("-0000") and not np.allclose(values, item["lm"], atol=0.01):
                raise ValueError(f"{uid}: empty history mismatch")
        else:
            prior[i, :k] = item["lm"]
    if not np.isfinite([read, ctx, prior]).all():
        raise ValueError("Non-finite scores")
    print(split, n, "active", active, flush=True)
    return dict(read=read, ctx=ctx, prior=prior, errors=errors, lengths=lengths,
                valid=valid, words=np.array([x["ref_len"] for x in items]),
                speakers=np.array([x["id"].split("-")[0] for x in items]))


def choose(data, gate, acoustic, marginal, gain, alpha, cap=None):
    """Minimize a weighted negative PMI proxy plus text prior on admitted candidates."""
    read = data["read"]
    allowed = data["valid"] & (read <= gate * read[:, :1])
    allowed[:, 0] = True
    if gate > 1:
        raise ValueError("Missing k0 coverage beyond the acoustic base score")
    delta = data["ctx"] - data["prior"]
    if cap is not None:
        # Bound the context log Bayes factor against the ASR 1-best.
        delta = np.clip(delta - delta[:, :1], -cap, cap)
    language = marginal * data["prior"] + gain * delta
    if cap is None and marginal == gain:
        language = gain * data["ctx"]
    cost = acoustic * read + language / data["lengths"] ** alpha
    return np.where(allowed, cost, np.inf).argmin(axis=1)


def grid():
    for gate in (1., .995, .99, .98, .97, .95):
        for alpha in (0., .25, .5, .75, 1.):
            yield "gated", (gate, 0, 1, 1, alpha)
            yield "gated_pmi", (gate, 0, 0, 1, alpha)
            for weight in (.25, .5, 1., 2., 4.):
                yield "reflect", (gate, 1, weight, weight, alpha)
                yield "prior", (gate, 1, weight, 0, alpha)
                yield "pmi", (gate, 1, 0, weight, alpha)
                for cap in (1., 2., 4., 8.):
                    yield "bounded", (gate, 1, weight, weight, alpha, cap)
                for beta in (1., .5, 1.5, 2., 3., 4.):
                    yield "split", (gate, 1, weight, weight * beta, alpha)


def edits(data, indices):
    return data["errors"][np.arange(len(indices)), indices]


def tune(dev):
    best = {}
    for name, params in grid():
        total = edits(dev, choose(dev, *params)).sum()
        if name not in best or total < best[name][0]:
            best[name] = (total, params)
    params = {name: p for name, (_, p) in best.items()}
    gate, acoustic, weight, _, alpha = params["reflect"]
    params["matched_prior"] = (gate, acoustic, weight, 0, alpha)
    params["matched_pmi"] = (gate, acoustic, 0, weight, alpha)
    return params


def evaluate(data, params):
    valid = data["valid"]
    indices = dict(first=np.zeros(len(valid), dtype=int),
                   read=choose(data, 1., 1, 0, 0, 0),
                   read095=np.where(valid, data["read"] * np.where(
                       np.arange(valid.shape[1]) == 0, .95, 1.), np.inf).argmin(axis=1),
                   oracle=np.where(valid, data["errors"], np.inf).argmin(axis=1))
    indices.update({name: choose(data, *p) for name, p in params.items()})
    return {name: edits(data, idx) for name, idx in indices.items()}


def paired(test, delta):
    _, ids = np.unique(test["speakers"], return_inverse=True)
    counts = np.bincount(ids, weights=test["words"])
    diffs = np.bincount(ids, weights=delta)
    draws = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
    samples = 100 * diffs[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(better=int((delta < 0).sum()), worse=int((delta > 0).sum()),
                delta_pp=100 * delta.sum() / counts.sum(),
                ci95=np.quantile(samples, [.025, .975]).tolist())


def main():
    from exp import config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=config.DEFAULT_DATA_ROOT.parent)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.root / "weights/Qwen2.5-7B/tokenizer.json"))
    dev = load(args.root, "LS-dev-clean", tokenizer)
    params = tune(dev)
    print(params, flush=True)
    test = load(args.root, "LS-clean", tokenizer)
    if set(test["speakers"]) & set(dev["speakers"]):
        raise ValueError("Speaker overlap")
    for data in (dev, test):
        results = evaluate(data, params)
        words = int(data["words"].sum())
        print(words, {k: (int(v.sum()), round(100 * float(v.sum()) / words, 4))
                      for k, v in results.items()})
    for method in ("split", "bounded", "pmi", "matched_prior", "matched_pmi"):
        for baseline in ("reflect", "gated", "read095"):
            print(method, "vs", baseline,
                  json.dumps(paired(test, results[method] - results[baseline])))


if __name__ == "__main__":
    main()
