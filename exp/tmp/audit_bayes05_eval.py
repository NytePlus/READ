# 实验目的：在冻结的五路中重放 READ + λ × 0.5B NLL，先独立选段再计算目标位置和全文词错。
# Sentences | positions | reference words | gate | length term
#        24 |        25 |             643 | none | none
"""Labels are used only after the LM run. No model calls or candidate generation."""

import argparse
import json
from collections import defaultdict
from itertools import combinations

import numpy as np
from audit_live24_eval import LIVE, assess, references, table

GRID = (
    0.0,
    0.25,
    0.5,
    0.63,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
    2.75,
    3.0,
    3.25,
    3.5,
    3.75,
    4.0,
    4.25,
    4.5,
    4.75,
    5.0,
    5.5,
    6.0,
    7.0,
    8.0,
    10.0,
    12.0,
    16.0,
)
LABELS = ("first", "distinct1", "second", "distinct2", "third", "distinct3", "fourth", "distinct4")


def stream(folder, label, refs):
    with (folder / (label + ".jsonl")).open() as fp:
        outputs = {r["id"]: r for r in map(json.loads, fp)}
    rows = json.loads((LIVE / ("production-" + label) / "five.json").read_bytes())
    assert len(outputs) == len(rows) == len(refs) == 24
    for method in next(iter(outputs.values()))["scores"]:
        items = []
        for row, (meta, ref, pos) in zip(rows, refs, strict=True):
            assert int(meta["number"]) == row["number"]
            seq = row["segments"]
            values = outputs[meta["id"]]["scores"][method]
            assert len(seq) == len(values)
            items.append(
                [dict(texts=s["texts"], reads=s["reads"], lm=lm) for s, lm in zip(seq, values, strict=True)]
            )
        yield method, items


def joint(items, refs, weights=GRID, breakpoints=True):
    read, lm, text = [], [], []
    limits = []
    for seq in items:
        start = len(read)
        for s in seq:
            a, losses, t = s["reads"], s["lm"], s["texts"]
            assert len(a) == len(losses) == len(t) == 5
            order = sorted(range(5), key=lambda j: (a[j], t[j]))
            read.append([a[j] for j in order])
            lm.append([losses[j] for j in order])
            text.append([t[j] for j in order])
        limits.append((start, len(read)))
    A = np.asarray(read, dtype=np.float64)
    L = np.asarray(lm, dtype=np.float64)
    assert np.isfinite(A).all() and np.isfinite(L).all()
    grid = set(weights)
    if breakpoints:
        events = {0.0}
        for a, losses in zip(A, L, strict=True):
            for j, k in combinations(range(5), 2):
                if losses[j] > losses[k]:
                    events.add((a[k] - a[j]) / (losses[j] - losses[k]))
        edges = sorted(events)
        grid.update(edges)
        grid.update((x + y) * 0.5 for x, y in zip(edges[:-1], edges[1:]))
        grid.add(2 * edges[-1] + 1.0)
    grid = sorted(grid)
    picks = np.argmin(A[None] + np.asarray(grid)[:, None, None] * L[None], axis=2)
    cache = {}
    for weight, path in zip(grid, picks, strict=True):
        missed = []
        hits = errors = whole = 0
        for idx, ((a, b), (s, ref, pos)) in enumerate(zip(limits, refs, strict=True)):
            key = idx, tuple(path[a:b])
            if key not in cache:
                txt = " ".join(t for j in range(a, b) if (t := text[j][path[j]]))
                cache[key] = assess(txt, ref, pos)
            er, stats = cache[key]
            hits += sum(int(h) for h, _ in stats)
            missed.extend(s["number"] for h, _ in stats if not h)
            errors += er
            whole += int(er == 0)
        yield dict(
            weight=weight,
            hits=hits,
            errors=errors,
            wer=round(100 * errors / 643, 4),
            whole=whole,
            miss=" ".join(missed),
        )


def evaluate(path):
    refs = list(references())
    assert sum(len(r) for _, r, _ in refs) == 643 and sum(len(p) for _, _, p in refs) == 25
    all_grid = []
    best = []
    labels = []
    grouped = defaultdict(list)
    for label in LABELS:
        if not (path / (label + ".jsonl")).is_file():
            continue
        labels.append(label)
        for method, items in stream(path, label, refs):
            rows = list(joint(items, refs))
            top = min(rows, key=lambda r: (-r["hits"], r["errors"], abs(r["weight"] - 2.5)))
            best.append(dict(snapshot=label, method=method, **top))
            for r in rows:
                if r["weight"] in GRID:
                    all_grid.append(dict(snapshot=label, method=method, **r))
                    grouped[method, r["weight"]].append(r)
    table(path / "grid.csv", all_grid)
    table(path / "upper.csv", best)
    common = []
    for (method, weight), rows in grouped.items():
        assert len(rows) == len(labels)
        common.append(
            dict(
                method=method,
                weight=weight,
                total=sum(v["hits"] for v in rows),
                minimum=min(v["hits"] for v in rows),
                errors=sum(v["errors"] for v in rows),
                misses="|".join(
                    label + " " + r["miss"] for label, r in zip(labels, rows, strict=True) if r["miss"]
                ),
            )
        )
    table(path / "common.csv", common)
    print("labels", labels)
    for r in sorted(common, key=lambda x: (-x["minimum"], -x["total"], x["errors"]))[:10]:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    evaluate(LIVE / p.parse_args().tag)
