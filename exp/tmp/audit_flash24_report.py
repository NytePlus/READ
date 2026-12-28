# 实验目的：按同一条音频和同一组原四路逐项复核 24 句的第五路效果，分开统计直接改写和最后采纳。
# 组别       | 句数 | 参考词 | 位置 | 四路命中 | 直接命中 | 五路命中 | 五路总错数
# 默认思考   | 24   | 643    | 25   | 5        | 8        | 6        | 31
# 关闭思考   | 24   | 643    | 25   | 5        | 7        | 6        | 31
# 本地 Llama | 24   | 643    | 25   | 5        | 8        | 7        | 30
"""Read all 24 fixed decisions. Only aggregate tables and hit flags are suitable for the PR."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from audit_fifth_base import RUN, SYSTEMS, corpus_dir, language, save, wer
from audit_fifth_generate import FORMAT
from audit_fifth_report import REPORT, TARGETS, verify_and_eval, write_csv
from audit_fifth_targets import GAP_COLUMNS, decisions, describe, flip_gap, wanted
from audit_flash24_generate import CONFIGS, cohort, digest, PROJECTION, EXPECTED

KEYS = ("official", "four", "placebo", "edited", "fifth")
RARE = {"abbe conti", "quinson", "sharduris", "wylder"}


def main():
    local = RUN.name == "llama24"
    assert FORMAT == "C" and (RUN.name in CONFIGS or local)
    assert digest(PROJECTION) == EXPECTED
    previous = RUN.parent / "runC"
    inputs, items, table, choices, gaps = {}, [], [], [], []
    checks, usage, reasons, models = Counter(), Counter(), Counter(), Counter()
    REPORT.mkdir(parents=True, exist_ok=True)
    for ds, ids in cohort().items():
        path = verify_and_eval(ds, partial=True)
        recs = wanted([path], ids)
        exported = {} if local else wanted([RUN / "candidates" / (ds + ".jsonl")], ids)
        with path.open() as snapshot:
            assert sum(1 for _ in snapshot) == len(ids)
        name = ds + ".jsonl"
        raw = wanted((RUN / "hyp").glob(ds + ".*.jsonl"), ids)
        refs = wanted([corpus_dir(ds) / name], ids)
        sources = wanted([RUN / "base" / name], ids)
        scores = wanted((RUN / "score").glob(ds + ".*.jsonl"), ids)
        llama = wanted([previous / "report" / name], ids)
        old = wanted((previous / "score").glob(ds + ".*.jsonl"), ids)
        for uid in sorted(ids):
            r, answer, s = recs[uid], raw[uid], scores[uid]
            assert r["targets"] and r["dataset"] == ds
            if not local:
                assert exported[uid]["texts"] == [s["edited"]] and exported[uid]["reason"] == r["reason"]
            else:
                assert s["edited"] == llama[uid]["hyp"]["edited"]
            assert not answer.get("searches", 0) and s["diag"]["fresh"]
            assert r["hyp"]["official"] == sources[uid]["hyp"]
            for k in ("four", "placebo"):
                checks[k + "_identical_scores"] += s[k] == old[uid][k]
                checks[k + "_identical_hyp"] += r["hyp"][k] == llama[uid]["hyp"][k]
            checks["matches_frozen"] += r["hyp"]["four"] == r["hyp"]["official"]
            reasons[r["reason"]] += 1
            models["Meta-Llama-3-8B-Instruct" if local else answer["provider_model"]] += 1
            for k in ("input_tokens", "output_tokens", "reasoning_tokens"):
                usage[k] += answer.get(k) or 0
            usage["reasoning_reported"] += answer.get("reasoning_tokens") is not None
            inputs[ds, uid] = r
            choices.extend(decisions(s, language(ds), ds, uid))
            ref = wer(refs[uid]["text"], language(ds))
            for t in r["targets"]:
                items.append(t)
                for branch in ("four", "placebo", "fifth"):
                    gaps.append(flip_gap(s[branch] or s["placebo"], branch, language(ds), ref, t))
            table.append(
                [
                    ds,
                    uid,
                    ", ".join(t["target"] for t in r["targets"]),
                    r["reason"],
                    refs[uid]["text"],
                    *sources[uid]["sources"],
                    answer["generated"],
                    answer["finish"],
                    *[r["hyp"][k] for k in KEYS],
                    *[r["errors"][k] for k in KEYS],
                    llama[uid]["hyp"]["fifth"],
                    llama[uid]["errors"]["fifth"],
                ]
            )

    assert len(items) == 25 and len(inputs) == 24 and set(TARGETS) == {t["target"] for t in items}
    assert sum(row["units"] for row in inputs.values()) == 643
    assert len(gaps) == 75
    assert checks["four_identical_hyp"] == checks["placebo_identical_hyp"] == 24
    scopes = {
        "all": items,
        "intended": [t for t in items if not t["other_sense"]],
        "common": [t for t in items if t["target"] not in RARE],
        "rare": [t for t in items if t["target"] in RARE],
        "not_in_four": [t for t in items if not t["any4"]],
    }
    summaries = {k: describe(group, inputs) for k, group in scopes.items()}
    overview = []
    for scope, summary in summaries.items():
        for k in KEYS:
            hits, n = summary["total"][k], summary["total"]["n"]
            errors, units = summary["errors"][k], summary["units"]
            overview.append(
                [
                    scope,
                    k,
                    summary["utterances"],
                    units,
                    errors,
                    round(100 * errors / units, 4),
                    n,
                    hits,
                    round(100 * hits / n, 2),
                    summary["types_hit"][k],
                ]
            )
    save(
        REPORT / "flash24.json",
        dict(
            thinking=CONFIGS.get(RUN.name, "n/a"),
            models=models,
            checks=checks,
            usage=usage,
            reasons=reasons,
            summaries=summaries,
        ),
    )
    write_csv(
        REPORT / "overview.csv",
        [
            "scope",
            "method",
            "sentences",
            "units",
            "errors",
            "WER_pct",
            "occurrences",
            "hits",
            "recall_pct",
            "types_hit",
        ],
        overview,
    )
    columns = ["dataset", "id", "position", "target", "other_sense", "any4", *KEYS]
    data = [
        [
            t["dataset"],
            t["id"],
            t["index"],
            t["target"],
            t["other_sense"],
            t["any4"],
            *[t["hits"][k] for k in KEYS],
        ]
        for t in items
    ]
    write_csv(REPORT / "hits.csv", columns, data)
    write_csv(
        REPORT / "occurrences.csv",
        columns + [k + "_aligned" for k in KEYS],
        [row + [t["forms"][k] for k in KEYS] for row, t in zip(data, items, strict=True)],
    )
    write_csv(
        REPORT / "utterances.csv",
        [
            "dataset",
            "id",
            "targets",
            "reason",
            "reference",
            *SYSTEMS,
            "generated",
            "finish",
            *KEYS,
            *[k + "_errors" for k in KEYS],
            "llama_fifth",
            "llama_fifth_errors",
        ],
        table,
    )
    write_csv(
        REPORT / "decisions.csv",
        [
            "dataset",
            "id",
            "branch",
            "segment",
            "start",
            "end",
            "source",
            "selected",
            "text",
            "acoustic_nll",
            "language_nll",
            "cost",
        ],
        choices,
    )
    write_csv(REPORT / "gaps.csv", GAP_COLUMNS, sorted(gaps))
    files = (
        "overview.csv",
        "hits.csv",
        "occurrences.csv",
        "utterances.csv",
        "decisions.csv",
        "gaps.csv",
        "flash24.json",
    )
    with ZipFile(REPORT / "details.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(REPORT / name, arcname=Path(name).name)
    print("verification", dict(checks), dict(usage), dict(reasons))
    print("overall", [o for o in overview if o[0] == "all"])
    print(
        "gains",
        [
            (t["target"], *[t["hits"][k] for k in KEYS])
            for t in items
            if len({t["hits"][k] for k in KEYS}) > 1
        ],
    )


def compare():
    """Join all three replays on IDs and positions. Never publish a transcript."""
    runs = {"ds_default": "deepseek24", "ds_off": "deepseek24plain", "llama": "llama24"}
    release = RUN / "release"
    release.mkdir(exist_ok=True)
    ids = cohort()
    for ds, keys in ids.items():
        scores = [wanted((RUN / path / "score").glob(ds + ".*.jsonl"), keys) for path in runs.values()]
        for uid in keys:
            for method in ("four", "placebo"):
                assert all(s[uid][method] == scores[0][uid][method] for s in scores), (uid, method)

    for table, size, fields, metrics in (
        (
            "hits",
            25,
            ["dataset", "id", "position", "target", "other_sense", "any4", "four", "placebo"],
            ["edited", "fifth"],
        ),
        (
            "utterances",
            24,
            ["dataset", "id", "four_errors", "placebo_errors"],
            ["reason", "edited_errors", "fifth_errors"],
        ),
    ):
        data = {}
        header = fields.copy()
        if table == "utterances":
            header.append("units")
        for label, path in runs.items():
            folder = RUN / path / "report"
            with (folder / (table + ".csv")).open(encoding="utf-8-sig") as f:
                records = list(csv.DictReader(f))
            assert len(records) == size
            units = {}
            if table == "utterances":
                for ds in ids:
                    with (folder / (ds + ".snapshot.jsonl")).open() as fh:
                        units.update({(ds, r["id"]): r["units"] for r in map(json.loads, fh)})
            header.extend(label + "_" + key for key in metrics)
            observed = set()
            for row in records:
                key = tuple(row[k] for k in fields)
                assert key not in observed
                observed.add(key)
                if key not in data:
                    data[key] = list(key) + ([units[key[:2]]] if units else [])
                elif units:
                    assert data[key][len(fields)] == units[key[:2]]
                data[key].extend(row[k] for k in metrics)
            assert observed == data.keys() and len(data) == size
        assert all(len(v) == len(header) for v in data.values())
        write_csv(release / ("flash24-" + table + ".csv"), header, [v for _, v in sorted(data.items())])
        print("paired", table, len(data))
    for name in runs.values():
        info = json.loads((RUN / name / "report/flash24.json").read_text())
        assert info["checks"]["matches_frozen"] == 24
    print("identical four and placebo scores", sum(map(len, ids.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare", action="store_true", help="FIFTH_RUN is the parent of all three finished runs"
    )
    if parser.parse_args().compare:
        compare()
    else:
        main()
