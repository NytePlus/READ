"""Full-candidate Table 2 Bayes decoding with no acoustic gate."""
import argparse
import json
from pathlib import Path

import numpy as np

from exp.table2_kl_aligned import GROUPS, prepare, read


def decisions(batch, beta):
    # Rows are already ordered by raw READ, then text. No 0.95 adjustment.
    bayes = batch.cost.argmin(axis=1)
    zero, _, divergence = batch.dynamic(0.)
    if np.any(divergence) or not np.array_equal(zero, batch.pick(batch.p)):
        raise ArithmeticError("Zero KL must preserve the vote prior")
    tied = batch.p == batch.p.max(axis=1, keepdims=True)
    tie_bayes = np.where(tied, batch.cost, np.inf).argmin(axis=1)
    return dict(bayes=bayes, zero=zero, zero_bayes_tie=tie_bayes, fixed=batch.fixed(beta))


def evaluate(root, out, lang, ds, policy):
    batch = prepare(root, ds, ds in GROUPS[lang][0], lang, policy["lam"])
    selected = decisions(batch, policy["beta"])
    errors = {k: batch.errors(v) for k, v in selected.items()}
    result = dict(dataset=ds, n=len(batch.utts), units=batch.words, segments=batch.count,
                  disputed=len(batch.p), lam=policy["lam"], beta=policy["beta"],
                  errors={k: int(v.sum()) for k, v in errors.items()},
                  rates={k: 100 * int(v.sum()) / batch.words for k, v in errors.items()})
    with (out / f"{ds}.jsonl").open("w") as f:
        for i, (uid, ref, _, _, lo, hi, _) in enumerate(batch.utts):
            print(json.dumps(dict(id=uid, units=len(ref),
                                  choices={k: v[lo:hi].tolist() for k, v in selected.items()},
                                  errors={k: int(v[i]) for k, v in errors.items()})), file=f)
    (out / f"{ds}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("exp/results/t2bayes"))
    parser.add_argument("--language", choices=GROUPS)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    policies = read(Path("docs/table2-kl-aligned.json"))["policies"]
    for lang in ([args.language] if args.language else GROUPS):
        dev, tests = GROUPS[lang]
        for ds in dev + tests:
            evaluate(args.root, args.out, lang, ds, policies[lang])


if __name__ == "__main__":
    main()
