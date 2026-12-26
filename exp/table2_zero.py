"""Table 2: force zero KL for the original vote prior and for gated system votes."""
import argparse
import json
from pathlib import Path

import numpy as np

from exp.table2_kl_aligned import GROUPS, prepare


def evaluate(root, out, lang, ds, weight):
    d = prepare(root, ds, ds in GROUPS[lang][0], lang, weight)
    vote, _, kl = d.dynamic(0.)
    if kl.any() or not np.array_equal(d.vote_prior(np.ones_like(d.p, bool)), d.p):
        raise ValueError("Nonzero KL or vote mismatch")
    allowed = d.admitted()
    gated_p = d.vote_prior(allowed)
    # KL(q || gated_p) <= 0 implies q = gated_p. No LM tilt is possible.
    picks = dict(reflect=d.cost.argmin(1), gated=d.gated(), zero=vote,
                 gated_zero=d.pick(gated_p), tau_zero=d.gated(0.),
                 both_zero=d.pick(d.vote_prior(d.admitted(0.))))
    if not allowed[np.arange(len(allowed)), picks["gated_zero"]].all():
        raise ValueError("Selected excluded candidate")
    errors = {name: d.errors(pick) for name, pick in picks.items()}
    with (out / f"{ds}.jsonl").open("w") as f:
        for i, (uid, ref, _, _, lo, hi, _) in enumerate(d.utts):
            row = dict(id=uid, units=len(ref), disputed=hi-lo, eps=0.,
                       errors={k: int(v[i]) for k, v in errors.items()})
            print(json.dumps(row, allow_nan=False), file=f)
    delta = errors["gated_zero"] - errors["gated"]
    stats = dict(n=len(d.utts), units=d.words, segments=d.count, disputed=len(d.p),
                 lam=weight, eps=0., tau=.125, gamma=.05,
                 filtered_segments=int((~allowed).any(1).sum()),
                 better=int((delta < 0).sum()), worse=int((delta > 0).sum()),
                 errors={k: int(v.sum()) for k, v in errors.items()},
                 rates={k: 100 * int(v.sum()) / d.words for k, v in errors.items()})
    print(ds, stats, flush=True)
    (out / f"{ds}.json").write_text(json.dumps(stats, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("exp/results/t2zero"))
    parser.add_argument("--language", choices=GROUPS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for lang in ([args.language] if args.language else GROUPS):
        dev, test = GROUPS[lang]
        weight = 1.01 if lang == "en" else .48
        for ds in dev + test:
            evaluate(args.root, args.out, lang, ds, weight)


if __name__ == "__main__":
    main()
