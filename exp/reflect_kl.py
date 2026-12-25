"""Select a KL budget on LS-dev-clean, then apply the frozen policy to test sets."""
import argparse
import json
from pathlib import Path

import numpy as np

from eval.scoring import REFLECTScore
from exp.reflect_mi import paired

# Keep the previous REFLECT fusion coefficient and acoustic gate unchanged.
LM_WEIGHT = 2.
SCORER = REFLECTScore(lambda_=LM_WEIGHT)
BUDGETS = (0., .001, .005, .01, .02, .03, .04, *(i / 20 for i in range(1, 81)),
           5., 6., 8., 10., 16., 32.)
BETAS = tuple(2. ** (i / 4) for i in range(-24, 45))


def load(root, cache, split):
    from exp.data import load_nbest_bundle

    items = load_nbest_bundle(root / "exp/results/reflect-full", split, root / "data",
                              lm_stage="lm_qwen25_7b", read_stage="read_norm")
    filename = "full_ls.jsonl" if split == "LS-clean" else f"whisper_{split}.jsonl"
    asr = {}
    with (cache / filename).open() as f:
        for row in map(json.loads, f):
            if row["id"] in asr:
                raise ValueError("Duplicate ASR ID")
            asr[row["id"]] = row
    if set(asr) != {r["id"] for r in items} or len(asr) != len(items):
        raise ValueError(f"Incomplete {split} ASR scores")
    for item in items:
        row = asr[item["id"]]
        if row["texts"] != item["texts"] or len(row["logp"]) != len(item["texts"]):
            raise ValueError(f"Candidate mismatch for {item['id']}")
        item["logp"] = row["logp"]
    return items


def batches(items):
    sizes = np.array([len(x["texts"]) for x in items])
    for k in np.unique(sizes):
        idx = np.flatnonzero(sizes == k)
        def matrix(key):
            return np.array([items[i][key] for i in idx])
        read, lm = matrix("read"), matrix("lm")
        yield idx, matrix("logp"), read, lm, matrix("edits")


def tune(items):
    dynamic = np.zeros(len(BUDGETS), dtype=int)
    fixed = np.zeros(len(BETAS), dtype=int)
    for idx, p, read, lm, edits in batches(items):
        costs = SCORER.combine(read, lm)
        rows = np.arange(len(idx))
        for j, eps in enumerate(BUDGETS):
            q = SCORER.kl_posterior(read, lm, p, budget=eps).probabilities
            dynamic[j] += edits[rows, q.argmax(axis=1)].sum()
        for j, beta in enumerate(BETAS):
            choice = (p - costs / beta).argmax(axis=1)
            fixed[j] += edits[rows, choice].sum()
    # Ascending grids, first minimum wins. Include zero to permit no change.
    return dict(dev="LS-dev-clean", lm_weight=LM_WEIGHT,
                budget=BUDGETS[dynamic.argmin()], fixed_beta=BETAS[fixed.argmin()],
                budget_errors=list(zip(BUDGETS, dynamic.tolist())),
                beta_errors=list(zip(BETAS, fixed.tolist())))


def evaluate(items, policy, details):
    if policy["lm_weight"] != LM_WEIGHT or policy["dev"] != "LS-dev-clean":
        raise ValueError("Unexpected development configuration")
    n = len(items)
    eps = policy["budget"]
    choices, errors = {}, {}
    beta, actual = np.zeros(n), np.zeros(n)
    fixed_kl = np.zeros(n)
    probabilities = [None] * n
    for idx, p, read, lm, edits in batches(items):
        costs = SCORER.combine(read, lm)
        result = SCORER.kl_posterior(read, lm, p, budget=eps)
        beta[idx], actual[idx] = result.beta, result.divergence
        for i, q in zip(idx, result.probabilities, strict=True):
            probabilities[i] = q.tolist()
        logp = p - np.logaddexp.reduce(p, axis=1, keepdims=True)
        fixed_logits = logp - costs / policy["fixed_beta"]
        fixed_logq = fixed_logits - np.logaddexp.reduce(fixed_logits, axis=1, keepdims=True)
        fixed_kl[idx] = (np.exp(fixed_logq) * (fixed_logq - logp)).sum(axis=1)
        picks = dict(
            first=np.zeros(len(idx), dtype=int),
            asr=p.argmax(axis=1),
            unit=(read + lm).argmin(axis=1),
            reflect=costs.argmin(axis=1),
            gated=np.where(read <= read[:, :1], costs, np.inf).argmin(axis=1),
            fixed=fixed_logits.argmax(axis=1),
            dynamic=result.probabilities.argmax(axis=1),
            oracle=edits.argmin(axis=1),
        )
        for name, pick in picks.items():
            choices.setdefault(name, np.zeros(n, dtype=int))[idx] = pick
            errors.setdefault(name, np.zeros(n, dtype=int))[idx] = edits[np.arange(len(idx)), pick]
    if (actual > eps + 1e-8).any():
        raise ArithmeticError("Infeasible KL solution")
    with details.open("w") as f:
        for i, item in enumerate(items):
            row = dict(id=item["id"], beta=float(beta[i]) if np.isfinite(beta[i]) else "inf",
                       kl=float(actual[i]), fixed_kl=float(fixed_kl[i]), q=probabilities[i],
                       choices={k: int(v[i]) for k, v in choices.items()},
                       edits={k: int(v[i]) for k, v in errors.items()})
            print(json.dumps(row, allow_nan=False), file=f)
    words = np.array([x["ref_len"] for x in items])
    speakers = np.array([x["id"].split("-")[0] for x in items])
    stats = dict(words=words, speakers=speakers)
    active = (beta > 0) & np.isfinite(beta)
    return dict(
        n=n, words=int(words.sum()), speakers=len(np.unique(speakers)),
        budget=eps, fixed_beta=policy["fixed_beta"],
        metrics={k: dict(errors=int(v.sum()), wer=100 * int(v.sum()) / int(words.sum()))
                 for k, v in errors.items()},
        dynamic_minus={k: paired(stats, errors["dynamic"] - errors[k])
                       for k in ("reflect", "gated", "fixed", "asr", "unit")},
        diagnostics=dict(
            active=int(active.sum()), zero_beta=int((beta == 0).sum()),
            infinite_beta=int(np.isinf(beta).sum()),
            active_beta_p10_p50_p90=np.quantile(beta[active], [.1, .5, .9]).tolist()
            if active.any() else [],
            fixed_above_budget=int((fixed_kl > eps + 1e-8).sum()),
            fixed_mean_kl=float(fixed_kl.mean()), fixed_max_kl=float(fixed_kl.max()),
            mean_kl=float(actual.mean()), max_kl=float(actual.max()),
            max_active_residual=float(np.max(abs(actual[active] - eps), initial=0.)),
            changed_vs_asr=int((choices["dynamic"] != choices["asr"]).sum())))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    from exp import config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("tune", "test"))
    parser.add_argument("--root", type=Path, default=config.DEFAULT_DATA_ROOT.parent)
    parser.add_argument("--cache", type=Path, default=Path("exp/results"))
    parser.add_argument("--out", type=Path, default=Path("exp/results/kl"))
    parser.add_argument("--tests", nargs="+", choices=("LS-clean", "LS-other"),
                        default=["LS-clean", "LS-other"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    frozen = args.out / "policy.json"
    if args.phase == "test":
        policy = json.loads(frozen.read_text())
    for split in (["LS-dev-clean"] if args.phase == "tune" else args.tests):
        items = load(args.root, args.cache, split)
        if args.phase == "tune":
            policy = tune(items)
            write(frozen, policy)
        summary = evaluate(items, policy, args.out / f"{split}.jsonl")
        write(args.out / f"{split}.json", summary)
        print(split, summary["budget"], summary["fixed_beta"], summary["metrics"], flush=True)


if __name__ == "__main__":
    main()
