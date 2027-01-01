# 实验目的：在保留原基准折扣的前提下，独立重算门限与路径，核对正式入口逐句逐段的选择。
# Snapshots | gamma | fixed tau | LM weight | encoder paths
#         4 | 0.05  |      0.10 |      2.50 | 4 + 1
"""Recompute decisions using the portable replay before looking up any labels."""

import argparse
import csv
import json
import os

from audit_live24_report import LIVE, base_systems, assess, metric, references, table
from audit_live24_replay_paths import rescore

LABELS = ("first", "distinct1", "second", "distinct2", "third", "distinct3", "fourth", "distinct4")


def gather(tag, label, base):
    official = {}
    for file in (LIVE / (tag + "-gated") / label).glob("*/final.jsonl"):
        for raw in file.read_text().splitlines():
            r = json.loads(raw)
            assert r["base"] == base[file.parent.name] and r["id"] not in official
            assert (r["gamma"], r["read_tau"], r["weight"]) == (0.05, 0.10, 2.5)
            official[r["id"]] = r
    directory = LIVE / ("production-" + label)
    with (directory / "sentences.csv").open(encoding="utf-8-sig") as file:
        ids = {int(r["number"]): r["id"] for r in csv.DictReader(file)}
    assert len(official) == len(ids) == 24 and official.keys() == set(ids.values())
    rows = json.loads((directory / "five.json").read_bytes())
    expected = {}
    for row in rows:
        n = row["number"]
        record = official[ids[n]]
        row["base"] = record["base"]
        expected[n] = dict(text=record["texts"][0], indices=[s["index"] for s in record["segments"]])
        for seg, check in zip(row["segments"], record["segments"], strict=True):
            assert seg["reads"] == check["reads"]
            seg["common"] = check["losses"]
            assert check["index"] in check["admissible"]
            for j, cost in enumerate(check["costs"]):
                assert abs(seg["reads"][j] + 2.5 * (seg["common"][j] + seg["length"][j]) - cost) < 1.0e-6
    paths = rescore(rows, "common", 2.5, tau=0.10)
    assert paths == expected
    (directory / "gate.json").write_text(
        json.dumps(
            dict(weight=2.5, tau=0.10, gamma=0.05, rows=rows, outputs=expected),
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return rows, ids


def validate(tag):
    base = base_systems()
    curves = []
    for label in LABELS:
        rows, ids = gather(tag, label, base)
        frozen = {}
        for tau in (0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, None):
            pred = rescore(rows, "common", 2.5, tau=tau)
            frozen[tau] = {ids[i]: r for i, r in pred.items()}
        refs = list(references())
        for tau, paths in frozen.items():
            result = metric(paths, refs)
            curves.append(
                dict(
                    snapshot=label,
                    prefix_gamma=0.05,
                    gate_gamma=0.05 if tau is not None else "",
                    tau=tau if tau is not None else "off",
                    **result,
                )
            )
            if tau == 0.10:
                details = []
                for meta, ref, positions in refs:
                    _, values = assess(paths[meta["id"]]["text"], ref, positions)
                    for (j, term), (hit, form) in zip(positions, values, strict=True):
                        details.append(dict(number=meta["number"], term=" ".join(term), hit=hit, form=form))
                table(LIVE / ("production-" + label) / "gate-positions.csv", details)
                print(label, "gated", result, flush=True)
    table(LIVE / "gates.csv", curves)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    validate(p.parse_args().tag)
