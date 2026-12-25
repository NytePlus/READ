"""Finite N-best joint distributions and posterior discrepancies, in nats."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def normalize(logp):
    z = np.logaddexp.reduce(logp)
    if not np.isfinite(z):
        raise ValueError("Missing probability mass")
    return logp - z


def kl(p, q):
    keep = np.isfinite(p)
    return float(np.exp(p[keep]) @ (p[keep] - q[keep]))


def compare(p, q):
    m = np.logaddexp(p, q) - math.log(2)
    return dict(kl_asr_ref=kl(p, q), kl_ref_asr=kl(q, p),
                js=(kl(p, m) + kl(q, m)) / 2,
                tv=float(np.abs(np.exp(p) - np.exp(q)).sum() / 2),
                agree=float(p.argmax() == q.argmax()),
                entropy_asr=-float(np.exp(p[np.isfinite(p)]) @ p[np.isfinite(p)]),
                entropy_ref=-float(np.exp(q[np.isfinite(q)]) @ q[np.isfinite(q)]))


def mutual_information(rows):
    # Each observation is (texts, normalized log conditional) for one audio ID.
    log_y = -math.log(len(rows))
    marginal = defaultdict(lambda: -math.inf)
    for texts, conditional in rows:
        for text, log_q in zip(texts, conditional, strict=True):
            marginal[text] = np.logaddexp(marginal[text], log_y + log_q)
    terms = []
    for texts, conditional in rows:
        for text, log_q in zip(texts, conditional, strict=True):
            if np.isfinite(log_q):
                log_joint = log_y + log_q
                log_product = log_y + marginal[text]
                terms.append(math.exp(log_joint) * (log_joint - log_product))
    return math.fsum(terms)


def merge(logp, groups):
    return np.array([np.logaddexp.reduce(logp[idx]) for idx in groups])


def summarize(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def bootstrap(rows, speakers):
    _, ids = np.unique(speakers, return_inverse=True)
    counts = np.bincount(ids)
    draws = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
    result = {}
    for key in ("js", "tv", "agree"):
        totals = np.bincount(ids, weights=[r[key] for r in rows])
        result[key] = np.quantile(totals[draws].sum(1) / counts[draws].sum(1),
                                  [.025, .975]).tolist()
    return result

def rank_information(pairs):
    # Draw independent candidate ranks from the two systems given the same audio.
    joint = sum(np.outer(np.exp(p), np.exp(q)) for p, q in pairs) / len(pairs)
    product = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
    mask = joint > 0
    return dict(n=len(pairs), joint=joint.tolist(),
                mi=float((joint[mask] * np.log(joint[mask] / product[mask])).sum()))


def main():
    from exp import config
    from exp.data import load_nbest_bundle
    from utils.normalizer import wer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=config.DEFAULT_DATA_ROOT.parent)
    parser.add_argument("--asr", type=Path, default=Path("exp/results/full_ls.jsonl"))
    args = parser.parse_args()
    with args.asr.open() as f:
        asr = {}
        for row in map(json.loads, f):
            if row["id"] in asr:
                raise ValueError("Duplicate utterance")
            asr[row["id"]] = row
    bundle = load_nbest_bundle(args.root / "exp/results/reflect-full", "LS-clean",
                               args.root / "data", lm_stage="lm_qwen25_7b",
                               read_stage="read_norm")
    if len(bundle) != len(asr):
        raise ValueError("Incomplete ASR cache")
    joint = defaultdict(list)
    metrics = defaultdict(list)
    errors = defaultdict(int)
    speakers = []
    excluded = []
    five = []
    for item in bundle:
        uid, texts = item["id"], item["texts"]
        row = asr[uid]
        if (texts != row["texts"] or len(set(texts)) != len(texts)
                or len(row["logp"]) != len(texts)):
            raise ValueError(uid)
        speakers.append(uid.split("-")[0])
        read, lm, whisper = map(np.asarray, (item["read"], item["lm"], row["logp"]))
        if not np.isfinite([read, lm, whisper]).all():
            raise ValueError(uid)
        p = normalize(whisper)
        allowed = read <= read[0]
        excluded.append(float(np.exp(p[~allowed]).sum()))
        q = normalize(-read - 2 * lm)
        gated = normalize(np.where(allowed, q, -np.inf))
        if len(texts) == 5:
            five.append((p, q))
        models = dict(asr=p, reflect=q, gated=gated, read=normalize(-read),
                      lm=normalize(-lm), unit=normalize(-read - lm))
        groups = defaultdict(list)
        for i, t in enumerate(texts):
            groups[wer(t, "en")].append(i)
        for name, logp in models.items():
            joint[name].append((texts, logp))
            errors[name] += item["edits"][logp.argmax()]
            if name != "asr":
                metrics[name].append(compare(p, logp))
        for name in ("asr", "reflect", "gated"):
            joint[name + "_words"].append((list(groups), merge(models[name], groups.values())))
        pw = joint["asr_words"][-1][1]
        for name in ("reflect_words", "gated_words"):
            metrics[name].append(compare(pw, joint[name][-1][1]))
        if len(texts) > 1:
            metrics["multi"].append(compare(p, q))
        if len(groups) > 1:
            metrics["multi_words"].append(compare(pw, joint["reflect_words"][-1][1]))
        if allowed.sum() > 1:
            metrics["admitted_multi"].append(compare(normalize(p[allowed]), gated[allowed]))
        metrics["admitted"].append(compare(normalize(p[allowed]), gated[allowed]))
    report = dict(
        n=len(bundle), words=sum(r["ref_len"] for r in bundle),
        rank_5=rank_information(five), errors=errors, gated_out_mass=float(np.mean(excluded)),
        gated_out_rows=sum(x > 0 for x in excluded),
        mi={name: mutual_information(rows) for name, rows in joint.items()},
        summary={name: dict(n=len(rows), **summarize(rows)) for name, rows in metrics.items()},
        ci95=bootstrap(metrics["reflect"], speakers))
    for values in report["summary"].values():
        for key, v in values.items():
            if math.isinf(v):
                values[key] = "infinite"
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
