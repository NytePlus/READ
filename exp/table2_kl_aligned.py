"""Reproduce the aligned Table 2 hyp caches and fit per-language KL policies."""
import argparse
import hashlib
import json
from pathlib import Path

import editdistance
import numpy as np

from utils.normalizer import lm, wer
from eval.segment_kl import solve_segments

GROUPS = {"en": (("LS-dev-clean",), ("LS-clean", "LS-other")),
          "zh-en": (("ASRU-dev", "TALCS-dev"), ("ASRU-test", "TALCS-test"))}
BUDGETS = [0., .0001, .001, .0025, .005, .01, .025] + [i / 20 for i in range(1, 41)] + [2.5, 3., 3.5, 4., 4.5, 5., 5.5, 6., 6.5, 7., 7.5, 8., 9., 10., 12., 16., 24., 32., 64.]
BETAS = [2. ** (i / 4) for i in range(-24, 45)]
BASE = 3  # Omni, as in the fixed-base aligned Table 2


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


def prepare(root, ds, dev, language, weight):
    ref, shards, cache, _ = paths(root, ds, dev)
    refs, raw, scored = lines([ref]), lines(shards), read(cache)
    if not refs or not (refs.keys() == raw.keys() == scored.keys()):
        raise ValueError(f"{ds} incomplete: {len(refs)}, {len(raw)}, {len(scored)}")
    utts, prior, costs, reads, nll, txt, base = [], [], [], [], [], [], []
    count = 0
    for uid, segments in scored.items():
        start = len(costs)
        parts, disputed, read_parts = [], [], []
        count += len(segments)
        for j, ((pairs, norms, vals), seg) in enumerate(zip(segments, raw[uid]["segments"], strict=True)):
            r, ts = seg["reads"], seg["texts"]
            assert len(r) == len(ts) == 4
            ordered = sorted((min(v for v, z in zip(r, ts) if z == t), t) for t in set(ts))
            if ordered != list(map(tuple, pairs)) or [lm(t, language) for _, t in pairs] != norms:
                raise ValueError(f"Segment mismatch: {ds}/{uid}/{j}")
            parts.append(pairs[0][1])
            read_parts.append(ts[min(range(4), key=lambda i: (r[i] * (.95 if i == BASE else 1.), i != BASE))])
            if not vals:
                assert len(set(norms)) == 1
                continue
            assert set(norms) == set(vals)
            # Sort by READ then text so argmin exactly reproduces the aligned baseline.
            indices = sorted(range(4), key=lambda i: (r[i], ts[i], i))
            norm = [lm(ts[i], language) for i in indices]
            p = [norm.count(t) / 4 if i == norm.index(t) else 0. for i, t in enumerate(norm)]
            rs = [r[i] for i in indices]
            ls = [vals[n][0] for n in norm]
            prior.append(p)
            reads.append(rs)
            nll.append(ls)
            costs.append([v + weight * l for v, l in zip(rs, ls)])
            txt.append([ts[i] for i in indices])
            base.append(indices.index(BASE))
            disputed.append(j)
        target = wer(refs[uid]["text"], language)
        read_err = editdistance.eval(target, wer(" ".join(filter(None, read_parts)), language))
        utts.append((uid, target, parts, disputed, start, len(costs), read_err))
    print(ds, len(utts), count, len(costs), flush=True)
    return Batch(utts, count, language, txt, np.array(prior), np.array(costs),
                 np.array(reads), np.array(nll), np.array(base))


class Batch:
    def __init__(self, utts, count, lang, texts, p, cost, r, l, base):
        self.utts, self.count, self.lang, self.texts = utts, count, lang, texts
        self.p, self.cost, self.r, self.l, self.base = p, cost, r, l, base
        if not np.isfinite(cost).all():
            raise ValueError("Invalid score")
        self.cache = [{} for _ in utts]
        self.words = sum(len(u[1]) for u in utts)
        self.active = np.array([i for i, u in enumerate(utts) if u[3]], dtype=int)
        self.starts = np.array([utts[i][4] for i in self.active], dtype=int)
        self.owner = np.repeat(np.arange(len(self.active)), np.diff(np.r_[self.starts, len(p)]))
        self.gap = cost - cost.min(axis=1, keepdims=True)
        self.gap[p == 0] = 0.
        self.opt = np.where(self.gap == 0, p, 0.)
        self.limit = np.add.reduceat(-np.log(self.opt.sum(1)), self.starts)
        self.limit = np.maximum(self.limit, 0.)

    def errors(self, picks):
        out = np.empty(len(self.utts), dtype=int)
        for i, (_, ref, parts, indices, lo, hi, _) in enumerate(self.utts):
            key = picks[lo:hi].tobytes()
            saved = self.cache[i]
            if key not in saved:
                for j, m in enumerate(indices):
                    parts[m] = self.texts[lo+j][picks[lo+j]]
                hyp = wer(" ".join(filter(None, parts)), self.lang)
                saved[key] = editdistance.eval(ref, hyp)
            out[i] = saved[key]
        return out

    def pick(self, q):
        best = q.argmax(1)
        rows = np.arange(len(q))
        return np.where(q[rows, self.base] == q[rows, best], self.base, best)

    def fixed(self, beta):
        return self.pick(self.p * np.exp(-self.gap / beta))

    def dynamic(self, eps):
        beta = np.zeros(len(self.utts))
        kl = np.zeros_like(beta)
        if eps == 0:
            beta[self.active] = np.inf
            return self.pick(self.p), beta, kl
        kl[self.active] = self.limit
        bind = self.limit > eps
        q = self.opt.copy()
        if bind.any():
            mask = bind[self.owner]
            owner = np.cumsum(bind)[self.owner[mask]] - 1
            starts = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
            p, gap = self.p[mask], self.gap[mask]

            def tilt(t):
                scale = t[owner, None]
                w = p * np.exp(-scale * gap)
                z = w.sum(1)
                d = -np.log(z) - scale[:, 0] * (gap * w).sum(1) / z
                return w, np.add.reduceat(d, starts)

            hi = 1. / np.maximum.reduceat(gap.max(1), starts)
            lo = np.zeros_like(hi)
            for _ in range(128):
                below = tilt(hi)[1] < eps
                if not below.any():
                    break
                lo[below] = hi[below]
                hi[below] *= 2
            for _ in range(44):
                mid = (lo + hi) / 2
                ok = tilt(mid)[1] <= eps
                lo = np.where(ok, mid, lo)
                hi = np.where(ok, hi, mid)
            q[mask], actual = tilt(lo)
            if max(abs(actual - eps)) > 1e-8:
                raise ArithmeticError("Budget mismatch")
            beta[self.active[bind]] = 1. / lo
            kl[self.active[bind]] = actual
        return self.pick(q), beta, kl

    def admitted(self, tau=.125):
        rows = np.arange(len(self.cost))
        allowed = self.r <= (.95 * (1. + tau) * self.r[rows, self.base, None])
        allowed[rows, self.base] = True
        return allowed

    def gated(self, tau=.125):
        return self.pick(np.where(self.admitted(tau), -self.cost, -np.inf))

    def vote_prior(self, allowed):
        """Count admitted systems before merging equivalent normalized texts."""
        weights = np.zeros_like(self.p)
        for j, texts in enumerate(self.texts):
            first = {}
            for i in np.flatnonzero(allowed[j]):
                key = lm(texts[i], self.lang)
                weights[j, first.setdefault(key, i)] += 1.
            if not first:
                raise ValueError("No system admitted")
        return weights / weights.sum(axis=1, keepdims=True)


def tune(batches, expected):
    actual = sum(int(d.errors(d.cost.argmin(1)).sum()) for d in batches)
    if actual != expected:
        raise ValueError(f"Failed to reproduce dev optimum: {actual} vs {expected}")
    fixed = [(b, sum(int(d.errors(d.fixed(b)).sum()) for d in batches)) for b in BETAS]
    curve = [(e, sum(int(d.errors(d.dynamic(e)[0]).sum()) for d in batches)) for e in BUDGETS]
    return dict(positive_eps=min(curve[1:], key=lambda x: x[1])[0], beta=min(fixed, key=lambda x: x[1])[0], eps=min(curve, key=lambda x: x[1])[0],
                beta_errors=fixed, budget_errors=curve)


def fit(root, out, lang):
    dev, _ = GROUPS[lang]
    lam, expected, grid = fit_lambda(root, dev)
    data = [prepare(root, s, True, lang, lam) for s in dev]
    policy = dict(dev=dev, language=lang, lam=lam, lambda_errors=grid,
                  **tune(data, expected))
    print(lang, lam, policy["beta"], policy["eps"], flush=True)
    (out / f"{lang}.policy.json").write_text(json.dumps(policy) + "\n")


def evaluate(root, out, lang, ds):
    policy = read(out / f"{lang}.policy.json")
    data = prepare(root, ds, ds in policy["dev"], lang, policy["lam"])
    dynamic, beta, kl = data.dynamic(policy["eps"])
    positive, pb, pk = data.dynamic(policy["positive_eps"])
    picks = dict(reflect=data.cost.argmin(1), gated=data.gated(), votes=data.pick(data.p),
                 fixed=data.fixed(policy["beta"]), dynamic=dynamic, positive=positive,
                 old=(data.r + .63 * data.l).argmin(1))
    errors = {k: data.errors(v) for k, v in picks.items()}
    errors["read095"] = np.array([u[-1] for u in data.utts])
    # Cross-check independent scalar solver including any binding budgets.
    check = set(data.active[::31]) | set(np.flatnonzero((pb > 0) & np.isfinite(pb))[:128])
    for i in check:
        lo, hi = data.utts[i][4:6]
        oracle = solve_segments(data.p[lo:hi], data.cost[lo:hi], policy["positive_eps"])
        if not np.isclose(pb[i], oracle.beta) or abs(pk[i] - oracle.divergence) > 1e-8:
            raise ArithmeticError("Scalar KL cross-check failed")
    if kl.max() > policy["eps"] + 1e-8 or pk.max() > policy["positive_eps"] + 1e-8:
        raise ArithmeticError("KL budget exceeded")
    with (out / f"{ds}.jsonl").open("w") as f:
        for i, (uid, ref, _, _, lo, hi, _) in enumerate(data.utts):
            row = dict(id=uid, units=len(ref), disputed=hi-lo,
                       beta=float(beta[i]) if np.isfinite(beta[i]) else "inf",
                       kl=float(kl[i]), positive_beta=float(pb[i]), positive_kl=float(pk[i]),
                       errors={k: int(v[i]) for k, v in errors.items()})
            print(json.dumps(row, allow_nan=False), file=f)
    results = dict(dataset=ds, metric="WER" if lang == "en" else "MER", n=len(data.utts),
                   units=data.words, segments=data.count, disputed=len(data.p),
                   lambda_hyp=policy["lam"], eps=policy["eps"], fixed_beta=policy["beta"],
                   positive_eps=policy["positive_eps"], active=int(((beta > 0) & np.isfinite(beta)).sum()),
                   positive_active=int((pb > 0).sum()), max_kl=float(kl.max()),
                   mean_kl=float(kl.mean()), scalar_checks=len(check),
                   errors={k: int(v.sum()) for k, v in errors.items()},
                   rates={k: 100 * int(v.sum()) / data.words for k, v in errors.items()})
    print(ds, results, flush=True)
    (out / f"{ds}.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["tune", "evaluate"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("exp/results/t2kl"))
    parser.add_argument("--language", choices=GROUPS)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for lang in ([args.language] if args.language else GROUPS):
        if args.phase == "tune":
            fit(args.root, args.out, lang)
        else:
            dev, test = GROUPS[lang]
            for ds in dev + test:
                evaluate(args.root, args.out, lang, ds)


if __name__ == "__main__":
    main()
