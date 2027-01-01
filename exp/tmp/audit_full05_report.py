# 实验目的：逐句核对四个全量集的分母、错误与重放凭据，发布配对比较、关键词复测及演示用的统计数据。
# WER or MER (%) | LS-clean | LS-other | ASRU-test | TALCS-test
# Five-way, 160  |    1.658 |    3.321 |     8.806 |     23.556
# Half retrieval |    1.580 |    3.256 |     9.239 |     23.369
"""The report has no model, scoring, gateway or network dependencies."""

import csv
import hashlib
import json
import os
from collections import Counter
from itertools import chain
from pathlib import Path

ROOT = Path(os.environ["FULL05"])
REPORT = ROOT / "report"
DEV = ROOT.parent / "live24" / "bayes05"
SIZES = {"LS-clean": 2620, "LS-other": 2939, "ASRU-test": 16152, "TALCS-test": 15000}
SOURCE_PAIRS = [("full", "history"), ("half", "history"), ("full", "retrieval"), ("full", "none")]
DISPLAY = [
    ("none", "无前文"),
    ("history", "仅历史"),
    ("retrieval", "仅检索"),
    ("full", "历史和检索，不裁剪"),
    ("half", "仅检索减半"),
    ("64", "64"),
    ("96", "96"),
    ("128", "128"),
    ("160", "160 · 主方案"),
    ("256", "256"),
    ("history_last", "160 · 历史优先"),
    ("no_web", "160 · 去网页"),
    ("no_local", "160 · 去训练库"),
]


def load(path):
    def parse(key, val):
        if (
            not val
            or key in {"method", "control", "dataset", "metric", "target", "id", "group"}
            or key.startswith("word_")
            or key.endswith("_source")
            or key in {"budget", "word"}
        ):
            return val
        if key in {"pp", "low", "high", "rate", "mean_tokens", "weight"} or key.endswith(
            ("_rate", "_weight")
        ):
            return float(val)
        return int(val)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: parse(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


def save(name, rows):
    path = REPORT / (name + ".csv")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def by_dataset(name, ds):
    return load(REPORT / f"{ds}-{name}.csv")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def confirm(ds, sc, coverage):
    assert coverage["rows"] == SIZES[ds]
    folder = ROOT / "production" / ds
    receipt = json.loads((folder / "receipt.json").read_text())
    assert receipt["inputs"] == digest(ROOT / "final" / (ds + ".jsonl"))
    assert receipt["predictions"] == digest(folder / "decisions.jsonl")
    assert receipt["rows"] == SIZES[ds] and receipt["segments"] == coverage["segments"]
    assert receipt["dataset"] == ds
    seen = set()
    total = Counter()
    counts = Counter()
    tokens = Counter()
    cost = Counter()
    exact = Counter()
    paired = Counter()
    official = Counter()
    with (REPORT / (ds + ".jsonl")).open() as f:
        for r in map(json.loads, f):
            assert r["id"] not in seen
            seen.add(r["id"])
            er = {**r["errors"], "oracle4": r["oracle4"], "oracle5": r["oracle5"]}
            assert set(er) == set(sc)
            assert 0 <= er["oracle5"] <= min(er[k] for k in r["tokens"])
            assert 0 <= er["oracle4"] <= min(er["four"], er["baseline"])
            for k, v in r["sd"].items():
                assert len(v) == 3 and min(v) >= 0 and sum(v) == er[k]
                for p, x in enumerate(v):
                    cost[k, p] += x
                exact[k] += int(er[k] == 0)
            if r["development"]:
                counts["dev"] += 1
            else:
                official.update(er)
            counts["units"] += r["n"]
            total.update(er)
            tokens.update(r["tokens"])
            counts["shortened"] += int(r["tokens"]["160"] < r["tokens"]["full"])
            for c, x in er.items():
                paired[c, "improved"] += int(er["160"] < x)
                paired[c, "worse"] += int(er["160"] > x)
    assert len(seen) == SIZES[ds] and counts["dev"] == {"LS-clean": 12, "LS-other": 10}.get(ds, 0)
    for k, v in sc.items():
        assert v["n"] == len(seen) and v["units"] == counts["units"]
        assert total[k] == v["errors"] and round(total[k] * 100 / v["units"], 5) == v["rate"]
        if v["sub"] != "":
            assert [v["sub"], v["delete"], v["insert"]] == [cost[k, j] for j in range(3)]
            assert v["exact"] == exact[k]
        if v["mean_tokens"] != "":
            assert round(tokens[k] / len(seen), 2) == v["mean_tokens"]
    if counts["dev"]:
        for r in by_dataset("held", ds):
            assert r["n"] + counts["dev"] == len(seen) and r["errors"] == official[r["method"]]
    for d in by_dataset("deltas", ds):
        c = d["control"]
        assert total["160"] - total[c] == d["difference"]
        for field in ("improved", "worse"):
            assert d[field] == paired[c, field]
    weights = {r["weight"]: r for r in by_dataset("weights", ds)}
    assert len(weights) == 29
    for k in ("errors", "n", "units", "sub", "delete", "insert", "exact", "rate"):
        assert weights[2.5][k] == sc["160"][k]
    cuts = by_dataset("cuts063", ds)
    assert len(cuts) == 3 + len(SOURCE_PAIRS)
    assert {(r["method"], r["control"]) for r in cuts} == {
        ("160", "full"),
        ("half", "full"),
        ("160", "primary"),
        *SOURCE_PAIRS,
    }
    for contrast in cuts:
        assert contrast["method_errors"] - contrast["control_errors"] == contrast["difference"]
        if contrast["method"] == "160":
            assert contrast["method_errors"] == weights[0.63]["errors"]
        if contrast["control"] == "primary":
            assert contrast["control_errors"] == weights[2.5]["errors"]
    for row in by_dataset("length", ds):
        a, b = row["method"], row["control"]
        assert row["rows"] == len(seen) and row["segments"] == coverage["segments"]
        assert row["errors_delta"] == total[a] - total[b]
        assert row["deletions_delta"] == cost[a, 1] - cost[b, 1]
        assert row["empty_before"] + row["to_empty"] == row["empty_after"] + row["from_empty"]
        assert 0 <= row["helps_and_read_prefers_long"] <= row["longer_helps"] <= row["shorter_nonempty"]
    for row in chain(by_dataset("components", ds), by_dataset("sources", ds)):
        for label in ("method", "control"):
            assert row[label + "_errors"] == total[row[label]]
            assert row[label + "_rate"] == sc[row[label]]["rate"]
        assert row["method_errors"] - row["control_errors"] == row["difference"]
    [check] = by_dataset("halving", ds)
    assert check["method"] == "half" and check["control"] == "full"
    assert check["difference"] == total["half"] - total["full"]
    receipt["half_predictions"] = digest(ROOT / "half" / ds / "decisions.jsonl")
    return counts["shortened"], receipt


def comparison(sets):
    a = sum(s["cut"]["pp"] < 0 for s in sets)
    b = sum(s["cut"]["pp"] > 0 for s in sets)
    cuts = [100 * (1 - s["scores"]["160"]["mean_tokens"] / s["scores"]["full"]["mean_tokens"]) for s in sets]
    activity = [s["name"] for s in sets if s["cut"]["low"] > 0 or s["cut"]["high"] < 0]
    start = f"在 36,711 句上，把历史与检索合计限制在 160 个英文词或汉字以内，平均前文缩短了 {min(cuts):.1f}% 至 {max(cuts):.1f}%。"
    pattern = "，".join(
        f"{n} 套的错误率{label}" for n, label in [(a, "下降"), (b, "上升"), (len(sets) - a - b, "持平")] if n
    )
    if b == len(sets) == len(activity):
        return start + "四套数据的错误率均上升，四个配对差值的 95% 区间都不含零。"
    end = "、".join(activity) + " 的配对差值区间不含零。" if activity else "各组差值的 95% 配对区间均包含零。"
    return start + pattern + "。" + end


def crossed_inputs(cases, target):
    """Join predictions with the position table only after all inputs have been scored."""
    blocks = json.loads((REPORT / "cross-cases.json").read_bytes())
    table = load(REPORT / "cross.csv")
    positions = load(REPORT / "cross-positions.csv")
    keys = {r["method"] for r in table}
    index = {(r["method"], r["display_index"]): r for r in positions}
    assert len(keys) == len(table) == 16 and len(blocks) == len(cases) == 22
    assert len(index) == len(positions) == len(target) * len(keys)
    for r in table:
        assert r["n"] == 22 and r["positions"] == 23
        for field in ("hits", "history_match", "retrieval_match"):
            key = "hit" if field == "hits" else field
            assert r[field] == sum(index[r["method"], v["display_index"]][key] for v in target)
        assert r["rate"] == round(100 * r["errors"] / r["units"], 5)
    for entry in cases:
        n = entry["number"]
        variants = blocks.pop(str(n))
        assert set(variants) == keys
        assert variants["fff-160"] == entry["examples"]["160"]
        assert variants["fff-all"] == entry["examples"]["full"]
        for v in (m for m in target if m["number"] == n):
            for method, z in variants.items():
                m = next(q for q in z["markers"] if q["target"] == v["target"])
                r = index[method, v["display_index"]]
                for field in ("hit", "word", "target"):
                    assert m[field] == r[field]
        entry["cross"] = variants
    assert not blocks
    return table


def package(network=None):
    sets = []
    target = []
    summary = []
    receipts = []
    for ds, n in SIZES.items():
        scores = {r["method"]: r for r in by_dataset("metrics", ds)}
        [status] = by_dataset("coverage", ds)
        deltas = {r["control"]: r for r in by_dataset("deltas", ds)}
        cut = deltas["full"]
        [halve] = by_dataset("halving", ds)
        stats = {z["group"]: z for z in by_dataset("context", ds)}
        shortened, receipt = confirm(ds, scores, status)
        receipts.append(receipt)
        if ds.startswith("LS-"):
            target.extend(by_dataset("targets", ds))
        s = scores["160"]
        one = dict(
            name=ds.removesuffix("-test"),
            dataset=ds,
            metric=s["metric"],
            n=n,
            scores=scores,
            status=status,
            cut=cut,
            extra=deltas["four"],
            half_cut=halve,
            components=by_dataset("components", ds),
            sources=by_dataset("sources", ds),
            lengths=by_dataset("length", ds),
            weights=by_dataset("weights", ds),
            cuts063=by_dataset("cuts063", ds),
            context=stats,
            shortened=shortened,
        )
        sets.append(one)
        row = dict(dataset=ds, metric=s["metric"], n=n, units=s["units"])
        for k in (
            "official",
            "baseline",
            "four",
            "placebo",
            "guard_placebo",
            "offline5",
            "draft",
            "edited",
            "none",
            "history",
            "retrieval",
            "full",
            "half",
            "64",
            "96",
            "128",
            "160",
            "256",
            "guard5",
            "oracle4",
            "oracle5",
        ):
            row[k + "_pct"] = scores[k]["rate"]
        row.update(
            errors_full=scores["full"]["errors"],
            errors_160=s["errors"],
            delta_errors=cut["difference"],
            delta_pp=cut["pp"],
            low_pp=cut["low"],
            high_pp=cut["high"],
            better=cut["improved"],
            worse=cut["worse"],
            unchanged=n - cut["improved"] - cut["worse"],
            half_errors=scores["half"]["errors"],
            half_delta_errors=halve["difference"],
            half_pp=halve["pp"],
            half_low_pp=halve["low"],
            half_high_pp=halve["high"],
            mean_tokens_half=scores["half"]["mean_tokens"],
            five_vs_four_pp=deltas["four"]["pp"],
            mean_tokens_full=scores["full"]["mean_tokens"],
            mean_tokens_160=s["mean_tokens"],
            reduction_pct=round(100 * (1 - s["mean_tokens"] / scores["full"]["mean_tokens"]), 2),
            shortened=shortened,
            web_evidence=status["web"],
            local_evidence=status["local"],
            fallback=status["abstain"],
        )
        summary.append(row)
    with (DEV / "positions.csv").open(encoding="utf-8-sig") as f:
        order = {(int(r["number"]), r["target"]): j for j, r in enumerate(csv.DictReader(f), 1)}
    target.sort(key=lambda r: order[(r["number"], r["target"])])
    for r in target:
        r["display_index"] = order[(r["number"], r["target"])]
    assert len(order) == 25 and len({r["display_index"] for r in target}) == len(target) == 23
    assert len({r["number"] for r in target}) == 22 and sum(s["n"] for s in sets) == 36711

    def hits(k):
        return sum(r[k] for r in target)

    retest = (
        f"四套全量数据含开发集的 22 句、23 个位置。原四路覆盖 {hits('covered4')}/23，"
        f"加 Flash 后覆盖 {hits('covered5')}/23。四路基线选中 {hits('hit_baseline')} 个，"
        f"第五路单独命中 {hits('hit_edited')} 个，五路不裁剪选中 {hits('hit_full')} 个，"
        f"只减半检索内容选中 {hits('hit_half')} 个，裁到 160 后选中 {hits('hit_160')} 个。"
    )
    cases = []
    merged = []
    prompts = None
    for ds in ("LS-clean", "LS-other"):
        detail = json.loads((REPORT / (ds + "-cases.json")).read_bytes())
        if prompts is not None:
            assert prompts == detail["prompts"]
        prompts = detail["prompts"]
        cases.extend(detail["rows"])
        with (REPORT / (ds + "-gaps.csv")).open(encoding="utf-8-sig") as f:
            merged.extend(csv.DictReader(f))
    assert len(cases) == 22 and len(merged) == len(target) * 3
    for row in merged:
        row["display_index"] = order[int(row["number"]), row["target"]]
    assert len({(r["display_index"], r["method"]) for r in merged}) == len(merged)
    merged.sort(key=lambda r: (r["display_index"], r["method"]))
    assert len({str(v["number"]) for v in cases}) == 22
    for r in target:
        entry = next(z for z in cases if z["number"] == r["number"])
        for key in ("160", "full", "half"):
            m = next(z for z in entry["examples"][key]["markers"] if z["target"] == r["target"])
            assert m["hit"] == r["hit_" + key] and m["word"] == r["word_" + key]
    save("gaps", merged)
    misses = [r for r in target if not r["hit_160"]]
    missing = sum(not r["covered5"] for r in misses)
    selected = {r["display_index"]: r for r in merged if r["method"] == "160"}
    causes = Counter()
    for missed in misses:
        if not missed["covered5"]:
            continue
        gap = selected[missed["display_index"]]
        if gap["margin"] == "" or float(gap["margin"]) == 0:
            causes["other"] += 1
            continue
        assert float(gap["margin"]) < 0
        causes[
            "both"
            if max(float(gap["read_gap"]), float(gap["lm_gap"])) < 0
            else "read"
            if float(gap["read_gap"]) < 0
            else "lm"
        ] += 1
    assert sum(causes.values()) + missing == len(misses)
    cause = (
        f"裁到 160 后漏掉的 {len(misses)} 个位置中，{missing} 个在五条整句候选里都没写对。"
        f"其余 {len(misses) - missing} 个位置有正确候选。和最接近的正确片段相比，"
        f"{causes['both']} 个位置的 READ 和 LM 都支持错拼，"
        f"{causes['lm']} 个由 LM 造成落选，{causes['read']} 个由 READ 造成落选。"
    )
    if causes["other"]:
        cause += f"另有 {causes['other']} 个无法从单段代价差判断。"
    if network:
        assert network["planned"] == sum(r["status"]["requests"] for r in sets)
    obj = dict(
        web=network,
        cross=crossed_inputs(cases, target),
        summary=comparison(sets),
        retest=retest,
        diagnostic=cause,
        methods=DISPLAY,
        sets=sets,
        overlap=target,
        cases=cases,
        prompts=prompts,
    )
    save("overview", summary)
    save("overlap", target)
    save("receipts", receipts)
    for category in (
        "metrics",
        "coverage",
        "deltas",
        "held",
        "halving",
        "context",
        "components",
        "sources",
        "length",
        "weights",
        "cuts063",
    ):
        all_rows = [by_dataset(category, ds) for ds in SIZES if category != "held" or ds.startswith("LS-")]
        save(category, list(chain.from_iterable(all_rows)))
    (REPORT / "demo.json").write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    print(obj["summary"])
    print(retest)
    print(
        "Scored", sum(r["rows"] for r in receipts), "rows,", sum(r["segments"] for r in receipts), "segments."
    )


if __name__ == "__main__":
    package()
