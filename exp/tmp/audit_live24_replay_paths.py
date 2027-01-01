# 实验目的：仅用逐段候选和冻结的 READ、LM 代价复现五路选择，选择完成后可比对留档文本。
# Acoustic | original LM | public LM | any system bonuses in the guard6 replay
# READ     | Qwen2-0.5B  | Qwen2.5-7B| 0
"""Portable, standard-library-only reproduction of all five-way segment choices."""

import argparse
import csv
import json
import math
from pathlib import Path


def rescore(rows, method, weight, *, tau=None, gamma=0.05):
    paths = {}
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Expected a finite nonnegative LM weight")
    for row in rows:
        number = row["number"]
        if number in paths:
            raise ValueError("Duplicate row")
        selected = []
        words = []
        for s in row["segments"]:
            names = s["texts"]
            a = s["reads"]
            lm = s[method]
            length = s["length"]
            if any(len(seq) != 5 for seq in (names, a, lm, length)):
                raise ValueError("Expected exactly five alternatives")
            costs = [a[j] + weight * (lm[j] + length[j]) for j in range(5)]
            if tau is None:
                k = min(range(5), key=lambda j: (costs[j], a[j], names[j]))
            else:
                base = row["base"]
                if base not in range(4) or not 0 <= gamma < 1 or not math.isfinite(tau) or tau < 0:
                    raise ValueError("Invalid READ gate")
                limit = (1 - gamma) * a[base] * (1 + tau)
                eligible = [base] + [j for j in range(5) if j != base and a[j] <= limit]
                k = min(eligible, key=lambda j: (costs[j], j != base))
            words.append(names[k])
            selected.append(k)
        paths[number] = dict(text=" ".join(filter(None, words)), indices=selected)
    return paths


def verify(directory, paths, col):
    with (directory / "sentences.csv").open(encoding="utf-8-sig") as f:
        rows = {int(r["number"]): r[col] for r in csv.DictReader(f)}
    assert rows == {number: result["text"] for number, result in paths.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=Path(__file__).parent)
    p.add_argument("--prior", choices=("original", "common", "gated"), default="common")
    p.add_argument("--weight", type=float)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    rows = json.loads((args.directory / "five.json").read_bytes())
    settings = json.loads((args.directory / "settings.json").read_bytes())
    gate_path = args.directory / "gate.json"
    if args.check:
        for method, weight, col in (("original", 0.63, "original"), ("common", settings["common"], "shared")):
            paths = rescore(rows, method, weight)
            verify(args.directory, paths, col)
            print(method, weight, "matching utterances", len(paths))
        if gate_path.is_file():
            gate = json.loads(gate_path.read_bytes())
            paths = rescore(gate["rows"], "common", gate["weight"], gamma=gate["gamma"], tau=gate["tau"])
            assert paths == {int(n): value for n, value in gate["outputs"].items()}
            print("gated", gate["weight"], "matching utterances and indices", len(paths))
    elif args.prior == "gated":
        gate = json.loads(gate_path.read_bytes())
        weight = args.weight if args.weight is not None else gate["weight"]
        for n, record in rescore(
            gate["rows"], "common", weight, gamma=gate["gamma"], tau=gate["tau"]
        ).items():
            print(n, record["text"])
    else:
        weight = args.weight
        if weight is None:
            weight = settings[args.prior]
        for n, record in rescore(rows, args.prior, weight).items():
            print(n, record["text"])
