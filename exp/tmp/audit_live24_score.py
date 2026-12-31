# 实验目的：在同卡重复四路、占位五路、直接修正、检索五路，固定 READ 与原 REFLECT 分数。
# LS-clean | LS-other | SPGI-val | systems
#       12 |       10 |        2 | 4+1
"""No references, bonuses, target terms, HTTP or API calls in this stage."""

import argparse
from pathlib import Path

from audit_short24 import ROOT, SIZES, cohort
from audit_short24_score import Engine, score
from audit_verify24_score import candidates
from audit_fifth_base import read, rows

LIVE = ROOT.parent / "live24"


def main(keys, out):
    items = cohort()
    runs = {}
    for key in keys:
        dest = out / key
        dest.mkdir(parents=True, exist_ok=True)
        if key in {"word", "direct"}:
            runs[dest] = candidates(key, items)
        else:
            data = read(LIVE / key / "candidates.json")
            runs[dest] = {p["id"]: p for p in data}
            assert len(data) == len(items) == len(runs[dest])
    engine = Engine()
    for ds in SIZES:
        inputs = {r["q"]["id"]: r["q"]["current"] for r in items if r["ds"] == ds}
        score(engine, ds, inputs, runs)
        anchors = {}
        for dest in runs:
            results = rows(dest / "score" / (ds + ".jsonl"))
            for uid, record in results.items():
                anchor = record["four"], record["placebo"]
                assert anchors.setdefault(uid, anchor) == anchor
                assert runs[dest][uid]["text"] == record["edited"]
                assert record["diag"]["fresh"]
        assert anchors.keys() == inputs.keys()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+")
    a = p.parse_args()
    main(a.keys, a.out)
