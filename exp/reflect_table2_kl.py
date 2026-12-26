"""Evaluate utterance-budgeted KL rescoring on Table 2 four-system segments."""
import argparse
import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from eval.segment_kl import solve_segments
from eval.segments import join_segments
from eval.wer import edits
from exp.data import load_manifest, rows_at
from exp.reflect_table2 import _decode_utterance, _read_seg_text, _select_base_system
from utils.normalizer import lm, wer

CONFIG = dict(gamma=.05, tau=.125, alpha=.1, scope="from_seg",
              mode="gated-bayesian", lam=2.)
BUDGETS = [0., .01, .025] + [i / 20 for i in range(1, 41)] + [2.5, 3., 4., 6., 8.]
BETAS = [2. ** (i / 4) for i in range(-24, 45)]
TESTS = ("LS-clean", "LS-other")


def merge_votes(texts, costs, base):
    """One vote per system. Keep the cheapest realization for each LM text."""
    groups = {}
    for i, text in enumerate(texts):
        groups.setdefault(lm(text, "en"), []).append(i)
    weights = np.zeros(len(texts))
    for group in groups.values():
        i = min(group, key=lambda j: (costs[j], j != base, j))
        weights[i] = len(group) / len(texts)
    return weights


class Utterance:
    def __init__(self, row, language, reference, base):
        self.uid = row["id"]
        self.ref = wer(reference, "en")
        self.segments = row["segments"]
        self.base = base
        self.read = _read_seg_text(row, base)
        self.gated = _decode_utterance(row, language, base_idx=base, **CONFIG)
        self.indices, priors, costs = [], [], []
        for j, seg in enumerate(self.segments):
            scores = language["seg_scores"].get(str(j))
            if scores is None:
                if len({lm(t, "en") for t in seg["texts"]}) > 1:
                    raise ValueError(f"Missing LM scores for {self.uid}/{j}")
                continue
            read = np.array(seg["reads"])
            nll = np.array(scores["nll_from_seg"])
            lengths = np.array(scores["len_from_seg"])
            if not (len(seg["texts"]) == len(read) == len(nll) == len(lengths) == 4):
                raise ValueError(self.uid)
            s = read + CONFIG["lam"] * nll / np.maximum(lengths, 1) ** CONFIG["alpha"]
            self.indices.append(j)
            priors.append(merge_votes(seg["texts"], s, base))
            costs.append(s)
        self.prior = np.array(priors).reshape(-1, 4)
        self.costs = np.array(costs).reshape(-1, 4)
        self.error = lru_cache(None)(lambda text: edits(self.ref, wer(text, "en")))

    def decode(self, weights):
        picks = np.full(len(self.segments), self.base)
        for j, w in zip(self.indices, weights, strict=True):
            picks[j] = self.base if w[self.base] == w.max() else w.argmax()
        return join_segments([s["texts"][i] for s, i in zip(self.segments, picks, strict=True)])

    def dynamic(self, eps):
        if not self.indices:
            return self.gated, 0., 0.
        q, beta, kl = solve_segments(self.prior, self.costs, eps)
        return self.decode(q), beta, kl

    def fixed(self, beta):
        with np.errstate(divide="ignore"):
            return self.decode(np.log(self.prior) - self.costs / beta)


def sample(folder, split):
    rows = {}
    for size in (400, 1000):
        with zipfile.ZipFile(folder / f"table2_context_{size}_latest_with_lm.zip") as z:
            with z.open("samples.jsonl" if size == 400 else split + ".jsonl") as f:
                for row in map(json.loads, f):
                    if row["dataset"] != split:
                        continue
                    uid = row["id"]
                    if uid in rows and rows[uid]["lm_scores"] != row["lm_scores"]:
                        raise ValueError(f"Inconsistent export for {uid}")
                    rows[uid] = row
    result = []
    for row in rows.values():
        if row["lm_config"] != CONFIG:
            raise ValueError("Unexpected export configuration")
        scores = {str(s["segment"]): s["p_x_given_c"] for s in row["lm_scores"]
                  if s["p_x_given_c"] is not None}
        item = Utterance(row, {"seg_scores": scores}, row["reference"], 1)
        if item.read != row["predictions"]["read"] or item.gated != row["predictions"]["context"]:
            raise ValueError(f"Baseline mismatch for {item.uid}")
        result.append(item)
    return result


def full(args, split):
    segments = rows_at(args.run, split, args.segments)
    scores = rows_at(args.run, split, args.lm)
    refs = {x["id"]: x["text"] for x in load_manifest(split, args.data)}
    if not refs or refs.keys() != segments.keys() or refs.keys() != scores.keys():
        raise ValueError(f"Incomplete {split}: {len(refs)}, {len(segments)}, {len(scores)}")
    base = _select_base_system(segments)
    if any(r["base"] != base for r in scores.values()):
        raise ValueError("LM and segment base systems differ")
    return [Utterance(segments[k], scores[k], ref, base) for k, ref in refs.items()]


def tune(dev):
    active = [u for u in dev if u.indices]
    constant = sum(u.error(u.gated) for u in dev if not u.indices)
    curve = [(e, constant + sum(u.error(u.dynamic(e)[0]) for u in active)) for e in BUDGETS]
    fixed = [(b, constant + sum(u.error(u.fixed(b)) for u in active)) for b in BETAS]
    return dict(eps=min(curve, key=lambda x: x[1])[0], beta=min(fixed, key=lambda x: x[1])[0],
                budgets=curve, betas=fixed)


def evaluate(items, eps, beta, out):
    words = sum(len(u.ref) for u in items)
    errors = []
    with out.open("w") as f:
        for u in items:
            text, b, kl = u.dynamic(eps)
            hyps = dict(read=u.read, reflect=u.decode(-u.costs), gated=u.gated,
                        votes=u.decode(u.prior), fixed=u.fixed(beta), dynamic=text)
            err = {k: u.error(v) for k, v in hyps.items()}
            rec = dict(id=u.uid, beta=b if np.isfinite(b) else "inf", kl=kl,
                       active_segments=len(u.indices), edits=err)
            print(json.dumps(rec, allow_nan=False), file=f)
            errors.append(rec)
    totals = {k: sum(r["edits"][k] for r in errors) for k in errors[0]["edits"]}
    return dict(n=len(items), words=words, segments=sum(len(u.segments) for u in items),
                disputed=sum(len(u.indices) for u in items), base=items[0].base,
                max_kl=max(r["kl"] for r in errors),
                active=sum(r["beta"] not in (0., "inf") for r in errors),
                errors=totals, wer={k: 100 * v / words for k, v in totals.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, help="Directory containing both exported samples")
    parser.add_argument("--run", type=Path, help="Table 2 shard directory")
    parser.add_argument("--data", type=Path, help="Manifest directory")
    parser.add_argument("--segments", default="segments")
    parser.add_argument("--lm", default="lm_qwen25_7b")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.sample:
        policy = dict(source="Table 1 transfer only", eps=.70, beta=2. ** 2.5)
    else:
        if not args.run or not args.data:
            parser.error("Full evaluation requires --run and --data")
        dev = full(args, "LS-dev-clean")
        policy = dict(source="Table 2 LS-dev-clean", **tune(dev))
    (args.out / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    result = {}
    for split in TESTS if args.sample else ("LS-dev-clean", *TESTS):
        items = sample(args.sample, split) if args.sample else (
            dev if split == "LS-dev-clean" else full(args, split))
        result[split] = evaluate(items, policy["eps"], policy["beta"], args.out / (split + ".jsonl"))
        print(split, result[split], flush=True)
    report = dict(config=CONFIG, source=policy["source"], eps=policy["eps"],
                  beta=policy["beta"], results=result)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
