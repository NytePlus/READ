"""Reproduce the aligned Table 2 hyp caches and fit per-language KL policies."""
import argparse
import hashlib
import json
from pathlib import Path

import editdistance
import numpy as np

from utils.normalizer import lm, wer
from eval.segment_kl import Gate, distinct

GROUPS = {"en": (("LS-dev-clean",), ("LS-clean", "LS-other")),
          "zh-en": (("ASRU-dev", "TALCS-dev"), ("ASRU-test", "TALCS-test"))}
BUDGETS = (0., .001, .005, .01, .025, .05, .1, .2, .3, .5, .75, 1., 1.5,
           2., 3., 4., 5., 7.5, 10., 15., 20., 30., 50., 100.)


def read(path):
    return json.loads(path.read_text())


def lines(paths):
    records = {}
    for path in paths:
        with path.open() as f:
            for row in map(json.loads, f):
                uid = row["id"]
                if uid in records:
                    raise ValueError(f"Duplicate {uid} in {path}")
                records[uid] = row
    return records


def paths(root, ds, dev):
    x = root / ".worktrees/table2-extend-context/exp/results/table2-extension"
    a = x / "all-dev"
    en = ds.startswith("LS-")
    sub = x / "language-routing/asru-zh" if ds == "ASRU-test" else x
    ref = ((a if dev and not en else root) / "data" / f"{ds}.jsonl")
    raw = (a / "predictions" if dev and not en else sub / "data") / ds
    stage = "segments" if en else ("segments_mer_zh" if dev else "segments_mer")
    mode = "no" if ds.startswith("ASRU") else "hyp"
    scores = (a if dev else sub) / "cache" / mode / f"{ds}.json"
    if en and not dev:
        scores = root / ".worktrees/table2-weighted-aligned/exp/results/main-qwen2-05b-aligned-ctx4096-hyp" / f"{ds}.json"
    return ref, sorted(raw.glob(stage + ".*-of-*.jsonl")), scores, a / "results"


def fit_lambda(root, dev):
    curves = []
    for ds in dev:
        ref, shards, cache, results = paths(root, ds, True)
        grid = read(results / f"devgrid.{ds}.hyp.json")
        if ds.startswith("LS-"):
            assert read(results / "ls_history.json")["test_chapters_used"] == 0
        else:
            check = read(results / f"{ds}.split.json")
            assert not check["shared_ids"] and not check["same_audio_hashes"]
        for file, digest in [(ref, grid["ref_sha256"]), (cache, grid["lm_sha256"]),
                             *((s, grid["seg_sha256"][s.name]) for s in shards)]:
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Stale development grid for {ds}: {file}")
        if curves and grid["grid"] != values:
            raise ValueError("Different lambda grids")
        values = grid["grid"]
        curves.append(grid["errors"][0])
    totals = np.sum(curves, axis=0)
    return values[totals.argmin()], int(totals.min()), list(zip(values, totals.tolist()))


def prepare(root, ds, dev, language, weight, segment=False):
    ref, shards, cache, _ = paths(root, ds, dev)
    refs, raw, scored = lines([ref]), lines(shards), read(cache)
    if not refs or not (refs.keys() == raw.keys() == scored.keys()):
        raise ValueError(f"{ds} incomplete: {len(refs)}, {len(raw)}, {len(scored)}")
    utts, owners, reads, costs, texts = [], [], [], [], []
    count = 0
    for uid, segments in scored.items():
        start = len(owners)
        parts, indices = [], []
        count += len(segments)
        for j, ((pairs, norms, vals), seg) in enumerate(zip(segments, raw[uid]["segments"], strict=True)):
            r, ts = seg["reads"], seg["texts"]
            ordered = sorted((min(v for v, z in zip(r, ts) if z == t), t) for t in set(ts))
            if (len(r) != 4 or len(ts) != 4 or ordered != list(map(tuple, pairs))
                    or [lm(t, language) for _, t in pairs] != norms):
                raise ValueError(f"Segment mismatch: {ds}/{uid}/{j}")
            parts.append(pairs[0][1])
            if not vals:
                assert len(set(norms)) == 1
                continue
            assert set(norms) == set(vals)
            choices = distinct(pairs, norms, vals)
            pad = 4 - len(choices)
            reads.append([c[0] for c in choices] + [np.inf] * pad)
            costs.append([weight * c[2] for c in choices] + [0.] * pad)
            texts.append([c[1] for c in choices])
            indices.append(j)
            owners.append(len(utts))
        utts.append((uid, wer(refs[uid]["text"], language), parts, indices, start, len(owners)))
    if segment:
        owners = np.arange(len(reads))
    gate = Gate(reads, costs, owners, len(reads) if segment else len(utts))
    return Batch(utts, count, language, texts, gate)


class Batch:
    def __init__(self, utts, count, lang, texts, gate):
        self.utts, self.count, self.lang, self.texts = utts, count, lang, texts
        self.gate = gate
        self.words = sum(len(u[1]) for u in utts)
        self.cache = [{} for _ in utts]

    def errors(self, scales):
        picks = self.gate.pick(scales)
        out = np.empty(len(self.utts), dtype=int)
        for i, (_, ref, parts, indices, lo, hi) in enumerate(self.utts):
            key = picks[lo:hi].tobytes()
            saved = self.cache[i]
            if key not in saved:
                for j, m in enumerate(indices):
                    parts[m] = self.texts[lo+j][picks[lo+j]]
                hyp = wer(" ".join(filter(None, parts)), self.lang)
                saved[key] = editdistance.eval(ref, hyp)
            out[i] = saved[key]
        return out


def fit(root, out, lang, segment=False):
    dev, _ = GROUPS[lang]
    lam, expected, _ = fit_lambda(root, dev)
    batches = [prepare(root, ds, True, lang, lam, segment) for ds in dev]
    if sum(int(d.errors(np.ones(d.gate.n)).sum()) for d in batches) != expected:
        raise ValueError("Dev Bayes replay mismatch")
    policy = dict(segment=segment, dev=dev, lam=lam, bayes_errors=expected)
    for mode in ("hard", "soft"):
        curve = []
        for eps in BUDGETS:
            errors = sum(int(d.errors(d.gate.scales(eps, mode == "soft")).sum()) for d in batches)
            curve.append((eps, errors))
        # Include ungated Bayes explicitly. Prefer less intervention on ties.
        curve.append((None, expected))
        policy[mode] = min(reversed(curve), key=lambda v: v[1])[0]
        policy[mode + "_errors"] = curve
        print(lang, mode, policy[mode], curve, flush=True)
    (out / f"{lang}.policy.json").write_text(json.dumps(policy, indent=2) + "\n")


def evaluate(root, out, lang, ds):
    policy = read(out / f"{lang}.policy.json")
    data = prepare(root, ds, ds in policy["dev"], lang, policy["lam"], policy["segment"])
    g = data.gate
    scales = {"read": np.zeros(g.n), "bayes": np.ones(g.n)}
    budgets = {}
    for mode in ("hard", "soft"):
        eps = policy[mode]
        scales[mode] = np.ones(g.n) if eps is None else g.scales(eps, mode == "soft")
        budgets[mode] = eps
        if eps is None:
            finite = min(policy[mode + "_errors"][:-1], key=lambda x: x[1])[0]
            budgets[mode + "_finite"] = finite
            scales[mode + "_finite"] = g.scales(finite, mode == "soft")
    errors = {k: data.errors(v) for k, v in scales.items()}
    result = dict(n=len(data.utts), segment=policy["segment"], units=data.words, segments=data.count, lam=policy["lam"],
                  metric="WER" if lang == "en" else "MER", budgets=budgets, methods={})
    for name, t in scales.items():
        eps = budgets.get(name)
        actual = g.divergence(t)
        if eps is not None and actual.max() > eps + 1e-8:
            raise ArithmeticError("Budget exceeded")
        e = errors[name]
        delta = e - errors["bayes"]
        result["methods"][name] = dict(errors=int(e.sum()), rate=100 * int(e.sum()) / data.words,
                                       delta=int(delta.sum()), better=int((delta < 0).sum()),
                                       worse=int((delta > 0).sum()), reduced=int((t < 1).sum()),
                                       max_kl=float(actual.max()))
    with (out / f"{ds}.jsonl").open("w") as f:
        for i, (uid, ref, _, _, start, end) in enumerate(data.utts):
            def value(array):
                return array[start:end].tolist() if policy["segment"] else float(array[i])
            print(json.dumps(dict(id=uid, units=len(ref), kl=value(g.shift),
                                  scales={k: value(v) for k, v in scales.items()},
                                  errors={k: int(v[i]) for k, v in errors.items()})), file=f)
    (out / f"{ds}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(ds, {k: v["errors"] for k, v in result["methods"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["tune", "evaluate"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--segment", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--language", choices=GROUPS)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("exp/results/klgate-seg" if args.segment else "exp/results/klgate")
    args.out.mkdir(exist_ok=True, parents=True)
    for lang in ([args.language] if args.language else GROUPS):
        if args.phase == "tune":
            fit(args.root, args.out, lang, args.segment)
        else:
            if read(args.out / f"{lang}.policy.json")["segment"] != args.segment:
                raise ValueError("Mismatched gate granularity")
            dev, test = GROUPS[lang]
            for ds in dev + test:
                evaluate(args.root, args.out, lang, ds)


if __name__ == "__main__":
    main()
