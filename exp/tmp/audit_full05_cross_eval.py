# 实验目的：只在两个流程重合的语音上比较已冻结的 16 种输入组合，分别核对逐位置和整句结果。
# Full history, 160   | full | swap fifth | swap retrieval | swap both
# Hits in 23 positions |   10 |         11 |             17 |        23
"""Post-hoc analysis. No changed scores or test-set selection."""

import hashlib
import json
import re
from collections import Counter
from itertools import product

from audit_fifth_base import read, rows, wer
from audit_fifth_report import trace
from audit_full05_cross import DEST, LIMITS, source_data
from audit_full05_overlap import opposite
from audit_full05_report import DEV, REPORT, load, save
from model.probability.bayes05 import WEIGHT, context, decode

NAMES = {"f": "full", "d": "development"}


def check(parts, result, prompt):
    assert (
        result["weight"] == WEIGHT and result["context_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    )
    txt, decisions = decode(parts, [s["losses"] for s in result["segments"]])
    assert result["texts"] == [txt] and result["segments"] == decisions
    segments = [dict(texts=s["texts"], **d) for s, d in zip(parts, decisions, strict=True)]
    return txt, segments


def evaluate():
    dev = {r["id"]: r for r in read(DEV / "distinct4.json")}
    expected = {(r["number"], r["target"]): r for r in load(REPORT / "stages.csv") if r["full_160"] != ""}
    keys = ["".join(seq) + "-" + cap for cap in LIMITS for seq in product("fd", repeat=3)]
    counts = {key: Counter() for key in keys}
    details = []
    private = {}
    for ds in ("LS-clean", "LS-other"):
        data = rows(DEST / (ds + ".jsonl"))
        recorded = {r["number"]: r for r in read(REPORT / (ds + "-cases.json"))["rows"]}
        for uid, aligned, histories, evidence in source_data(ds):
            row = dev[uid]
            n = row["number"]
            ref = wer(row["reference"], "en")
            outputs = data.pop(uid)["outputs"]
            assert set(outputs) == set(keys) and str(n) not in private
            cases = private[str(n)] = {}
            for key in keys:
                sources, cap = key.split("-")
                fifth, h, p = sources
                prompt = context(histories[h], evidence[p], LIMITS[cap])
                txt, segments = check(aligned[fifth], outputs[key], prompt)
                errors = sum(trace(ref, wer(txt, "en"))[0])
                hits = 0
                past, retrieved, end = prompt.split("\n")
                assert not end and outputs[key]["context_tokens"] < 4096
                markers = []
                for m in row["markers"]:
                    item = opposite(segments, ref, m, txt)
                    v = expected[n, m["target"]]
                    if key in ("fff-160", "ddd-160"):
                        assert item["hit"] == v["full_160" if fifth == "f" else "dev_160"]
                    pattern = re.compile(r"\b" + re.escape(m["target"]) + r"\b", flags=re.IGNORECASE)
                    flags = dict(
                        history_match=int(bool(pattern.search(past))),
                        retrieval_match=int(bool(pattern.search(retrieved))),
                    )
                    counts[key].update(flags)
                    markers.append(item)
                    hits += item["hit"]
                    details.append(
                        dict(
                            method=key,
                            display_index=v["display_index"],
                            number=n,
                            target=m["target"],
                            hit=item["hit"],
                            word=item["word"],
                            **flags,
                        )
                    )
                tokens = outputs[key]["context_tokens"]
                cases[key] = dict(context=prompt, tokens=tokens, text=txt, segments=segments, markers=markers)
                counts[key].update(
                    n=1,
                    units=len(ref),
                    errors=errors,
                    exact=int(not errors),
                    positions=len(markers),
                    hits=hits,
                    tokens=tokens,
                )
            for k, orig in [("fff-160", "160"), ("fff-all", "full")]:
                assert cases[k] == recorded[n]["examples"][orig]
            assert cases["ddd-160"]["text"] == row["bayes"]
        assert not data
    assert len(expected) == 23 and len(private) == 22 and len(details) == 368
    result = []
    for key, count in counts.items():
        assert count["n"] == 22 and count["positions"] == 23
        sources, cap = key.split("-")
        c, h, p = (NAMES[k] for k in sources)
        tokens = count.pop("tokens")
        result.append(
            dict(
                method=key,
                fifth_source=c,
                history_source=h,
                retrieval_source=p,
                budget=cap,
                **count,
                rate=round(count["errors"] * 100 / count["units"], 5),
                mean_tokens=round(tokens / count["n"], 2),
            )
        )
        print(key, count["hits"], count["errors"], count["units"], count["exact"])
    save("cross", result)
    save("cross-positions", sorted(details, key=lambda d: (d["display_index"], d["method"])))
    (REPORT / "cross-cases.json").write_text(json.dumps(private, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    evaluate()
