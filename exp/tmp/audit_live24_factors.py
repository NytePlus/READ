# 实验目的：固定第一轮候选及 READ，对比分数模型大小、历史和检索片段，并测算原分段声学分的敏感性。
# Paired utterances | segments | positions | shared LM weights
#                24 |       87 |        25 | 0.63, 2.5
"""Separate LM capacity, public context and joint scaling, with no additional generation."""

from audit_live24_report import (
    LIVE,
    SYSTEM,
    base_systems,
    branches,
    data,
    metric,
    predict,
    references,
    table,
    trace,
)
from audit_fifth_base import wer


def main():
    corpus = data("rdlive24v/enhanced1/number")
    b = base_systems()
    z = branches(["rdlive24z-ac", "rdlive24z-small", "rdlive24z-large"])
    segments = 0
    for uid, row in corpus.items():
        seq = row["fifth"] or row["placebo"]
        assert z["rdlive24z-ac.repeated"][uid] == [s["reads"] for s in seq]
        segments += len(seq)
    assert segments == 87
    frozen = {}
    for model in ("small", "large"):
        for mode in ("past", "previous", "tail"):
            lm = z["rdlive24z-" + model + "." + mode]
            for weight in (0.63, 2.5):
                frozen[model, mode, weight] = predict(corpus, b, weight, lm)
    original = predict(corpus, b, 0.63)
    refs = list(references())
    rows = [dict(model=m, context=c, weight=w, **metric(seq, refs)) for (m, c, w), seq in frozen.items()]
    table(LIVE / "factors.csv", rows)
    gaps, _ = trace(corpus, original, refs, b)
    checks = []
    for item in gaps:
        if item["hit"]:
            continue
        uid = item["id"]
        i = item["segment"]
        j = SYSTEM.index(item["system"])
        k = SYSTEM.index(item["winner"])
        a, b_ = wer(item["offered"], "en"), wer(item["selected"], "en")
        entry = dict(
            number=item["number"],
            term=item["term"],
            side=item["side"],
            same_length=int(len(a) == len(b_)),
            substitutions=sum(x != y for x, y in zip(a, b_)) if len(a) == len(b_) else "",
        )
        for mode in ("repeated", "lower", "shared", "paired", "whole", "title", "full_title"):
            vals = z["rdlive24z-ac." + mode][uid][i]
            gap = vals[j] - vals[k]
            if mode == "repeated":
                assert abs(gap - item["read"]) < 1e-6
            entry[mode] = round(gap, 6)
        checks.append(entry)
    table(LIVE / "read-gaps.csv", checks)
    print("segments", segments, "paired", len(checks))


if __name__ == "__main__":
    main()
