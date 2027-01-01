# 实验目的：在 0.5B 已冻结的逐段输出中复核全部 25 个位置、全文词错以及替换成错误拼写的最小代价差。
# Snapshot | positions | full errors | total
# 1–4      | 25/25     | 13          | 643
# strict   | 25/25     | 14          | 643
"""References are opened in this offline reporting stage only. No model or search requests."""

import csv
import hashlib
import json
from statistics import mean

from audit_fifth_base import join, read, rows
from audit_live24_eval import LIVE, SYSTEM, assess, references, table

LABELS = "first distinct1 second distinct2 third distinct3 fourth distinct4".split()
DATASETS = ["LS-clean", "LS-other", "SPGI-val"]
DEST = LIVE / "bayes05"
DEST.mkdir(exist_ok=True)


def csv_rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def snapshot(label, refs):
    source = LIVE / ("production-" + label)
    base = LIVE / "rb05final" / label
    text = csv_rows(source / "sentences.csv")
    position = csv_rows(source / "positions.csv")
    five = read(source / "five.json")
    results, contexts = {}, {}
    for d in DATASETS:
        results.update(rows(base / d / "result.jsonl"))
        contexts.update(read(base / d / "contexts.json"))
    assert len(text) == len(five) == len(results) == len(refs) == 24
    detailed, sentences, locations = [], [], []
    for item, sent, (meta, ref, pos) in zip(five, text, refs, strict=True):
        n, uid = item["number"], sent["id"]
        assert int(sent["number"]) == n == int(meta["number"]) and meta["id"] == uid
        out = results[uid]
        prompt = contexts[uid]["text"]
        assert out["context_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
        assert out["context_units"] <= 160 and out["weight"] == 2.5
        seq = []
        for s, t in zip(item["segments"], out["segments"], strict=True):
            assert s["reads"] == t["reads"] and len(s["texts"]) == 5
            costs = [a + 2.5 * b for a, b in zip(t["reads"], t["losses"], strict=True)]
            assert costs == t["costs"]
            assert t["index"] == min(range(5), key=lambda i: (costs[i], s["reads"][i], s["texts"][i]))
            seq.append(dict(texts=s["texts"], **t))
        path = [s["texts"][s["index"]] for s in seq]
        pred = join(path)
        assert out["texts"] == [pred]
        errors, stats = assess(pred, ref, pos)
        hits = [z for z in position if int(z["number"]) == n]
        assert all(h for h, _ in stats)
        sentences.append(
            dict(
                number=n,
                id=uid,
                **{k: sent[k] for k in ("current", *SYSTEM, "four", "reference")},
                bayes=pred,
                errors=errors,
                units=out["context_units"],
                tokens=out["context_tokens"],
            )
        )
        markers = []
        for z, (orig, words), (ok, aligned) in zip(hits, pos, stats, strict=True):
            target = " ".join(words)
            assert target == z["target"] and int(z["coverage"]) == 1
            alternatives = []
            for i, s in enumerate(seq):
                simulated = []
                for j, t in enumerate(s["texts"]):
                    edit = join(path[:i] + [t] + path[i + 1 :])
                    correct, value = assess(edit, ref, [(orig, words)])[1][0]
                    simulated.append(dict(hit=int(correct), aligned=value))
                    if not correct:
                        alternatives.append((s["costs"][j] - s["costs"][s["index"]], i, j))
                s.setdefault("alignments", {})[target] = simulated
            if alternatives:
                margin, i, j = min(alternatives)
                s = seq[i]
                win = s["index"]
                r = s["reads"][j] - s["reads"][win]
                weighted_gap = 2.5 * (s["losses"][j] - s["losses"][win])
                assert abs(margin - r - weighted_gap) < 1e-6 and margin >= 0
            else:
                i = next(
                    k
                    for k in range(len(seq))
                    if not assess(join(path[:k] + path[k + 1 :]), ref, [(orig, words)])[1][0][0]
                )
                s = seq[i]
                win = s["index"]
                j = r = weighted_gap = margin = None

            def rounded(value):
                return round(value, 6) if value is not None else None

            entry = dict(
                number=n,
                id=uid,
                position=orig,
                target=target,
                base=z["four"],
                base_hit=int(z["four_hit"]),
                flash=z["flash"],
                flash_hit=int(z["flash_hit"]),
                selected=aligned,
                hit=int(ok),
                segment=i,
                selected_system=SYSTEM[win],
                competing_system=SYSTEM[j] if j is not None else "",
                competing=s["alignments"][target][j]["aligned"] if j is not None else "",
                read_gap=rounded(r),
                lm_gap=rounded(weighted_gap),
                margin=rounded(margin),
            )
            locations.append(entry)
            markers.append(entry)
        detailed.append(dict(**sentences[-1], markers=markers, segments=seq, context=contexts[uid]))
    totals = dict(
        snapshot=label,
        sentences=len(sentences),
        segments=sum(len(x["segments"]) for x in detailed),
        units=round(mean(x["units"] for x in sentences), 2),
        tokens=round(mean(x["tokens"] for x in sentences), 2),
        covered=sum(int(x["coverage"]) for x in position),
        hits=sum(z["hit"] for z in locations),
        errors=sum(x["errors"] for x in sentences),
        words=sum(len(ref) for _, ref, _ in refs),
        exact=sum(not x["errors"] for x in sentences),
    )
    assert totals["words"] == 643 and totals["hits"] == totals["covered"] == 25
    (DEST / (label + ".json")).write_text(json.dumps(detailed, ensure_ascii=False, allow_nan=False))
    if label == "distinct4":
        table(DEST / "table2_bayes05_positions.csv", locations)
        table(DEST / "table2_bayes05_sentences.csv", sentences)
        table(
            DEST / "positions.csv",
            [
                {k: v for k, v in r.items() if k not in ("id", "base", "flash", "competing")}
                for r in locations
            ],
        )
    return totals


if __name__ == "__main__":
    refs = list(references())
    stats = [snapshot(label, refs) for label in LABELS]
    table(DEST / "summary.csv", stats)
    for s in stats:
        print(s)
