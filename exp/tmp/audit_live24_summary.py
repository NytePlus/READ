# 实验目的：比较普通检索与严格过滤的冻结选择，对照原始、共享前文和无标签量纲估计。
# Rows per configuration | utterances | positions | one common LM scale
#                      1 |         24 |        25 | 0.63, 2.5, 5, frames/ASR word
"""Compute every row from saved model outputs. Score decisions precede label comparisons."""

import argparse
import json
from audit_live24_report import (
    LIVE,
    ablate,
    base_systems,
    branches,
    data,
    grid,
    metric,
    predict,
    references,
    table,
)

RUNS = [
    ("first", "rdlive24n/number", "rdlive24z-large"),
    ("second", "rdlive24r/live2/number", "rdlive24r-large"),
    ("distinct1", "rdlive24t/filtered1/number", "rdlive24t-filtered1"),
    ("distinct2", "rdlive24t/filtered2/number", "rdlive24t-filtered2"),
]


def run(count, tag, confirm, enhanced, fresh):
    b = base_systems()
    stats = []
    hold = []
    byweight = []
    methods = []
    choice = None
    weight = 2.5 if confirm or enhanced else 2 if tag else 5
    bundles = RUNS[:count]
    if enhanced:
        tag = enhanced
        bundles = []
        for i, label in enumerate(("first", "second", "third"), 1):
            bundles.append((label, tag + "/enhanced" + str(i) + "/number", None))
            bundles.append(("distinct" + str(i), tag + "/enhancedStrict" + str(i) + "/number", None))
    elif confirm:
        tag = confirm
        bundles = RUNS + [
            ("third", tag + "/live3/number", None),
            ("distinct3", tag + "/filtered3/number", None),
        ]
    if fresh:
        if enhanced:
            bundles.extend(
                [
                    ("fourth", fresh + "/enhanced4/number", None),
                    ("distinct4", fresh + "/enhancedStrict4/number", None),
                ]
            )
        elif confirm:
            bundles.extend(
                [("fourth", fresh + "/fresh4/number", None), ("distinct4", fresh + "/filtered4/number", None)]
            )
        else:
            raise ValueError("Use --fresh with --confirm or --enhanced")
    control = None
    calibration = json.loads((LIVE / "units.json").read_bytes())["equivalent_weight"]
    for label, key, lm in bundles:
        corpus = data(key)
        result_tag, subfolder = tag, label
        if label in ("fourth", "distinct4"):
            result_tag = fresh
            if confirm:
                subfolder = "before-" + label
        if tag:
            lm = result_tag + "-" + subfolder
        prior = branches([lm])[lm + (".tail" if tag else ".related")]
        anchors = {u: (row["four"], row["placebo"]) for u, row in corpus.items()}
        if control is None:
            control = anchors
        assert control == anchors
        variants = {
            "four": predict(corpus, b, 0.63, four=True),
            "original": predict(corpus, b, 0.63),
            "read": predict(corpus, b, 0.63, policy="read"),
            "read095": predict(corpus, b, 0.63, policy="read", factor=0.95),
            "lm": predict(corpus, b, 0.63, policy="lm"),
            "shared_lm": predict(corpus, b, 0.63, prior, policy="lm"),
            "shared_063": predict(corpus, b, 0.63, prior),
            "weight_only": predict(corpus, b, weight),
            "shared": predict(corpus, b, weight, prior),
            "shared_5": predict(corpus, b, 5, prior),
            "frame_ratio": predict(corpus, b, calibration, prior),
        }
        if tag:
            archived = {}
            for path in (LIVE / result_tag / subfolder).glob("*/final.jsonl"):
                for obj in map(json.loads, path.read_text().splitlines()):
                    archived[obj["id"]] = dict(
                        text=obj["texts"][0], indices=[s["index"] for s in obj["segments"]]
                    )
            assert variants["shared"] == archived
        if label == "first":
            choice = variants["shared"]
        if label == "second":
            print("identical winners", sum(choice[u] == r for u, r in variants["shared"].items()))
        refs = list(references())
        observed = ablate(corpus, refs)
        stats.append(dict(snapshot=label, **observed))
        for k, v in variants.items():
            row = dict(snapshot=label, common_weight=weight, method=k, **metric(v, refs))
            methods.append(row)
            print(label, k, row["hits"], row["errors"], row["whole"], row["miss"])
        series, held = grid(corpus, b, prior, refs)
        hold.extend(dict(snapshot=label, **r) for r in held)
        byweight.extend(dict(snapshot=label, **r) for r in series)
        print(label, "leave term out", sum(v["hits"] for v in held))
    out = LIVE / (
        "enhanced-overview" if enhanced else "confirm" if confirm else "overview-last" if tag else "overview"
    )
    out.mkdir(exist_ok=True)
    for name, records in (("holdout", hold), ("grid", byweight), ("coverage", stats), ("scores", methods)):
        table(out / (name + ".csv"), records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=4, choices=range(1, 5))
    method = p.add_mutually_exclusive_group()
    method.add_argument("--tail-tag", help="Independent public CLI job, evidence last, global weight 2")
    method.add_argument("--enhanced", help="Use edition retries and the locked weight 2.5")
    method.add_argument("--confirm", help="Repeat all three snapshot pairs at the locked weight 2.5")
    p.add_argument("--fresh", help="Add a fourth, independently retrieved snapshot")
    args = p.parse_args()
    run(args.count, args.tail_tag, args.confirm, args.enhanced, args.fresh)
