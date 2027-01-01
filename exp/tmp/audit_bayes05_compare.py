# 实验目的：核对不同上下文预算的实际 Qwen token 数与同一批关键词的复选准确率。
# Max units    | 64 | 96 | 128 | 160 | 192 | 256 | all
# Correct /200 |184 |192 | 196 | 200 | 192 | 192 | 200
"""No model generation. Verify input hashes against the recorded GPU jobs."""

import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from audit_bayes05_score import LIVE, SETS, inputs, prompts
from transformers import AutoTokenizer

from model.probability.bayes05 import UNIT


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load(path):
    return list(csv.DictReader(path.open(encoding="utf-8-sig")))


def digest(prompt, seq):
    return hashlib.sha256(json.dumps(["title", prompt, seq], sort_keys=True).encode()).hexdigest()


def main():
    tok = AutoTokenizer.from_pretrained(
        str(Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B")
    )
    base = LIVE / "rb05caps"
    grid = load(base / "grid.csv")
    stats = []
    for label in SETS:
        values = {r["id"]: r for r in map(json.loads, (base / (label + ".jsonl")).open())}
        contents = {
            u: (seq, prompts(label, u, hyp, hist, ev, "cap")) for _, u, hyp, hist, ev, seq in inputs(label)
        }
        for k in (64, 96, 128, 160, 192, 256, None):
            method = f"title-hard{k}kNone"
            units = []
            counts = []
            for u, (seq, variants) in contents.items():
                prompt = variants[method]
                assert values[u]["digest"][method] == digest(prompt, seq)
                units.append(len(UNIT.findall(prompt)))
                counts.append(min(4096, len(tok.encode(prompt, add_special_tokens=False))))
            assert not k or max(units) <= k
            (row,) = [
                x
                for x in grid
                if x["snapshot"] == label and x["method"] == method and float(x["weight"]) == 2.5
            ]
            stats.append(
                dict(
                    snapshot=label,
                    budget=k or "full",
                    mean_tokens=round(mean(counts), 3),
                    peak_tokens=max(counts),
                    mean_units=round(mean(units), 3),
                    hits=int(row["hits"]),
                    positions=25,
                    errors=int(row["errors"]),
                    words=643,
                    wer=row["wer"],
                    exact=row["whole"],
                    miss=row["miss"],
                )
            )
    dest = LIVE / "bayes05"
    table(dest / "crop.csv", stats)
    sensitivity = [r for r in load(base / "common.csv") if r["method"] == "title-hard160kNone"]
    table(dest / "sensitivity.csv", sensitivity)
    for k in (64, 96, 128, 160, 192, 256, "full"):
        sub = [s for s in stats if s["budget"] == k]
        print(
            k,
            round(mean(s["mean_tokens"] for s in sub), 2),
            sum(s["hits"] for s in sub),
            sum(s["errors"] for s in sub),
        )
    print("perfect weights", [z["weight"] for z in sensitivity if z["total"] == "200"])


if __name__ == "__main__":
    main()
