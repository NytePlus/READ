# 实验目的：锁定规则后在独立检索快照验证普通/严格过滤，并按原表的基准选取、门限与段前缀进行配对复核。
# Retrieval snapshots | policies | fixed weight | READ gate
#                   4 |        2 |          2.5 | gamma .05, tau .10
"""No labels, no external credentials. Use the full original corpus for base selection."""

import argparse
import json
import math
import os
from pathlib import Path
from audit_live24_editions import EditionSources
from audit_live24_order import Cached, SegmentPrior, benchmark, LIVE, ROOT, SIZES
from audit_live24_entry import save


def base_projection(dest):
    for ds in SIZES:
        d = dest / ds
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        with (ROOT.parent / "base" / (ds + ".jsonl")).open() as src:
            for buf in src:
                row = json.loads(buf)
                totals = [math.fsum(s["reads"][i] for s in row["segments"]) for i in range(4)]
                rows.append(dict(id=row["id"], totals=totals))
        save(d / "segments.0-of-1.jsonl", rows)
        print("full corpus", ds, len(rows), flush=True)


def run(tag, model, earlier):
    gate = LIVE / tag / "original"
    base_projection(gate)
    prior = Cached(SegmentPrior(str(model)))
    for n, label in enumerate(("first", "second", "third", "fourth"), 1):
        source = LIVE if n == 1 else LIVE / (("live" + str(n)) if n < 4 else "fresh4")
        extra = LIVE / "live3" if n < 4 else source
        for distinct in (False, True):
            key = ("enhancedStrict" if distinct else "enhanced") + str(n)
            name = ("distinct" + str(n)) if distinct else label
            snap = EditionSources(source, extra, LIVE / key, distinct=distinct)
            folder = (earlier if n < 4 else tag) + "/" + key + "/number"
            if n == 4:
                before = "filtered4" if distinct else "fresh4"
                benchmark(
                    prior,
                    tag,
                    "before-" + name,
                    tag + "/" + before + "/number",
                    source,
                    before if distinct else None,
                    weight=2.5,
                )
                benchmark(prior, tag, name, folder, source, None, weight=2.5, snapshot=snap)
            benchmark(
                prior, tag + "-gated", name, folder, source, None, weight=2.5, snapshot=snap, base_dir=gate
            )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("model", type=Path)
    p.add_argument("earlier")
    a = p.parse_args()
    run(a.tag, a.model, a.earlier)
