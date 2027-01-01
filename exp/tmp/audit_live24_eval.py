# 实验目的：冻结候选，逐个分解正确项相对于胜出项的 READ、LM 及长度差，并检查各分支独立选择。
# Sentences | positions | reference words | fixed lambda | length reward
#        24 |        25 |             643 |         0.63 | 4.5
"""Reference-only evaluation after the greedy paths have been frozen."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter

from audit_fifth_base import SYSTEMS, PARAMS, costs, rows, join
from audit_short24 import ROOT, SIZES
from audit_verify24_eval import assess, references

LIVE = ROOT.parent / "live24"
SYSTEM = (*SYSTEMS, "flash")
STANDARD = "rdlive24d/single"


def table(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def base_systems():
    choices = {}
    for ds in SIZES:
        counts = [[] for _ in SYSTEMS]
        with (ROOT.parent / "base" / (ds + ".jsonl")).open() as src:
            for buf in src:
                r = json.loads(buf)
                for j, bucket in enumerate(counts):
                    bucket.append(math.fsum(s["reads"][j] for s in r["segments"]))
        choices[ds] = min(range(len(counts)), key=lambda i: math.fsum(counts[i]))
    return choices


def data(source):
    out = {}
    for ds in SIZES:
        for uid, r in rows(LIVE / source / "score" / (ds + ".jsonl")).items():
            out[uid] = dict(r, ds=ds)
    assert len(out) == 24
    return out


def branches(paths):
    variants = {}
    for filename in paths:
        items = rows(LIVE / (filename + ".jsonl"))
        assert len(items) == 24
        for k in next(iter(items.values()))["scores"]:
            variants[filename + "." + k] = {uid: row["scores"][k] for uid, row in items.items()}
    return variants


def choose(row, base, *, acoustic=None, prior=None, policy="joint", factor=1.0, scale=1.0, four=False):
    seq = row["four"] if four else row["fifth"] or row["placebo"]
    parts = []
    idx = []
    for j, s in enumerate(seq):
        v = s["reads"] if acoustic is None else acoustic[j]
        a = [x * (factor if i == base else 1.0) for i, x in enumerate(v)]
        losses = s["losses"] if prior is None else prior[j]
        t = s["texts"]
        if policy == "read":
            k = min(range(len(v)), key=lambda i: (a[i], i != base))
        else:
            joint = costs(t, a, losses, "en")
            if policy == "lm":
                joint = [x - y for x, y in zip(joint, a, strict=True)]
            elif scale != 1.0:
                joint = [y + scale * (x - y) for x, y in zip(joint, a, strict=True)]
            k = min(range(len(v)), key=lambda i: (joint[i], a[i], t[i]))
        parts.append(t[k])
        idx.append(k)
    return {"text": join(parts), "indices": idx}


def metric(pred, refs):
    hits = errors = sentences = 0
    misses = []
    for sent, ref, pos in refs:
        er, ok = assess(pred[sent["id"]]["text"], ref, pos)
        errors += er
        sentences += int(not er)
        for (j, terms), (hit, form) in zip(pos, ok, strict=True):
            hits += hit
            if not hit:
                misses.append(str(sent["number"]))
    return dict(
        hits=hits, errors=errors, wer=round(100 * errors / 643, 4), whole=sentences, miss=" ".join(misses)
    )


def compare(systems, base, acoustics, priors, out):
    generated = {}

    def freeze(name, reads=None, lm=None, **kwargs):
        generated[name] = {
            u: choose(
                r, base[r["ds"]], acoustic=reads[u] if reads else None, prior=lm[u] if lm else None, **kwargs
            )
            for u, r in systems.items()
        }

    freeze("four", four=True)
    freeze("original")
    freeze("read", policy="read")
    freeze("read095", policy="read", factor=0.95)
    freeze("lm", policy="lm")
    generated["extra"] = {u: dict(text=r["edited"]) for u, r in systems.items()}
    for name, a in acoustics.items():
        freeze("read/" + name, a, policy="read")
        freeze("joint/" + name, a)
    for name, losses in priors.items():
        freeze("lm/" + name, lm=losses, policy="lm")
        freeze("joint/" + name, lm=losses)
        for n, a in acoustics.items():
            freeze(n + "/" + name, a, losses)
    (out / "paths.json").write_text(json.dumps(generated, ensure_ascii=False))
    refs = list(references())
    records = [dict(method=k, **metric(v, refs)) for k, v in generated.items()]
    table(out / "methods.csv", records)
    for r in records[:6] + sorted(records[6:], key=lambda x: (-x["hits"], x["errors"]))[:12]:
        print(r["method"], r["hits"], r["errors"], r["miss"])
    return generated, refs


def trace(rows_, preds, refs, base, acoustic=None, prior=None):
    points = []
    diagnostic = []
    for sent, ref, pos in refs:
        uid = sent["id"]
        row = rows_[uid]
        seq = row["fifth"] or row["placebo"]
        rec = preds[uid]
        k = rec["indices"]
        chosen = [s["texts"][w] for s, w in zip(seq, k, strict=True)]
        assert join(chosen) == rec["text"]
        selection = assess(rec["text"], ref, pos)[1]
        byword = [[] for _ in pos]
        for i, (seg, w) in enumerate(zip(seq, k, strict=True)):
            t = seg["texts"]
            a = seg["reads"] if acoustic is None else acoustic[uid][i]
            losses = seg["losses"] if prior is None else prior[uid][i]
            c = costs(t, a, losses, "en")
            assert min(range(len(c)), key=lambda j: (c[j], a[j], t[j])) == w
            for j in range(len(t)):
                txt = join([*chosen[:i], t[j], *chosen[i + 1 :]])
                delta = c[j] - c[w]
                dr = a[j] - a[w]
                dl = PARAMS[0] * (losses[j] - losses[w])
                length = delta - dr - dl
                if abs(length) < 1e-7:
                    length = 0.0
                diag = dict(
                    segment=i,
                    system=SYSTEM[j],
                    winner=SYSTEM[w],
                    delta=delta,
                    read=dr,
                    lm=dl,
                    length=length,
                    offered=t[j],
                    selected=t[w],
                )
                diagnostic.append(
                    dict(
                        number=int(sent["number"]),
                        id=uid,
                        acoustic=a[j],
                        nll=losses[j],
                        cost=c[j],
                        won=int(w == j),
                        **diag,
                    )
                )
                for v, (hit, _) in enumerate(assess(txt, ref, pos)[1]):
                    if hit:
                        byword[v].append(diag)
        full = [join(s["texts"][j] for s in row["four"]) for j in range(4)] + [row["edited"]]
        each = [assess(t, ref, pos)[1] for t in full]
        for idx, ((index, term), (ok, form), valid) in enumerate(zip(pos, selection, byword, strict=True)):
            hit = [x[idx][0] for x in each]
            d = dict(
                number=int(sent["number"]),
                id=uid,
                term=" ".join(term),
                position=index,
                four_cover=int(any(hit[:4])),
                cover=int(any(hit)),
                extra=hit[4],
                hit=ok,
                form=form,
                base=SYSTEM[base[row["ds"]]],
            )
            if ok:
                d["side"] = "correct"
            elif not valid:
                d["side"] = "no_single_switch"
            else:
                best = min(valid, key=lambda z: (z["delta"], z["read"], z["offered"]))
                d.update(best)
                dr, dl = best["read"], best["lm"] + best["length"]
                d["side"] = "both" if dr > 0 and dl > 0 else "READ" if dr > 0 else "LM"
                d["any_read_win"] = int(any(x["read"] <= 0 for x in valid))
                d["any_lm_win"] = int(any(x["lm"] + x["length"] <= 0 for x in valid))
                d["all_dominated"] = int(all(x["read"] > 0 and x["lm"] + x["length"] > 0 for x in valid))
            points.append(d)
    fields = list(dict.fromkeys(k for x in points for k in x))
    return [{k: x.get(k, "") for k in fields} for x in points], diagnostic


def run_cli():
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("--input", default=STANDARD)
    p.add_argument("--acoustic", nargs="*", default=[])
    p.add_argument("--priors", nargs="*", default=[])
    args = p.parse_args()
    folder = LIVE / args.dest
    folder.mkdir(exist_ok=True)
    systems = data(args.input)
    base = base_systems()
    print(base)
    all_a = branches(args.acoustic)
    all_l = branches(args.priors)
    preds, refs = compare(systems, base, all_a, all_l, folder)
    points, diagnostic = trace(systems, preds["original"], refs, base)
    table(folder / "misses.csv", points)
    table(folder / "parts.csv", diagnostic)
    print(Counter(x["side"] for x in points))
    for row in points:
        if not row["hit"]:
            print(
                row["number"],
                row["term"],
                row["side"],
                *(round(row[k], 4) if row[k] != "" else "" for k in ("read", "lm", "length", "delta")),
            )


if __name__ == "__main__":
    run_cli()
