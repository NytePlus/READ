# 实验目的：核验两套提示共用的逐句四路与原样第五路，并导出不含原始转写的对照数据。
# Sets        | English | Mixed | evaluation utterances
# original    | 5       | 2     | 78,973
# near-field  | 0       | 1     | 16,358
"""Final export after both formats finish. This script does not run any models."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from audit_fifth_base import ALI, MIX, SYSTEMS, TESTS, X, line, read, save, sha
from audit_fifth_report import intervals, write_csv
from audit_fifth_targets import GAP_COLUMNS


def verify_controls(root, ds):
    meta = read(root / "base" / (ds + ".meta.json"))
    n = meta["counts"]["utts"]
    checks = {}
    for path in sorted((root / "score").glob(ds + ".*-of-*.jsonl")):
        with path.open() as f:
            for row in map(json.loads, f):
                uid = row["id"]
                assert uid not in checks and row["diag"]["fresh"]
                controls = [row["four"], row["placebo"]]
                checks[uid] = hashlib.sha256(line(controls).encode()).hexdigest()
    assert len(checks) == n
    return checks


def joint(ds, a, c):
    left, right = verify_controls(a, ds), verify_controls(c, ds)
    assert left.keys() == right.keys()
    same = sum(left[u] == right[u] for u in left)
    print(ds, "same raw controls", same, "/", len(left))
    assert same == len(left), (ds, [u for u in left if left[u] != right[u]][:4])
    return hashlib.sha256(line(sorted(left.items())).encode()).hexdigest()


def generation_receipt(root, ds, summary):
    """Verify that every reported score still corresponds to a unique raw completion."""
    hashes = {}
    counts = Counter()
    for path in sorted((root / "hyp").glob(ds + ".*-of-*.jsonl")):
        with path.open("rb") as stream:
            for blob in stream:
                assert blob.endswith(b"\n")
                row = json.loads(blob)
                uid = row["id"]
                assert uid not in hashes
                hashes[uid] = hashlib.sha256(blob).hexdigest()
                counts.update(
                    utterances=1,
                    input_tokens=row["input_tokens"],
                    output_tokens=row["output_tokens"],
                    cutoffs=int(row["finish"] == "length"),
                )
    assert counts["utterances"] == summary["n"] and counts["cutoffs"] == summary["format"].get("cutoff", 0)
    digest = hashlib.sha256(line(sorted(hashes.items())).encode()).hexdigest()
    for path in sorted((root / "score").glob(ds + ".*-of-*.jsonl")):
        with path.open() as stream:
            for row in map(json.loads, stream):
                assert hashes.pop(row["id"]) == row["row_hash"]
    assert not hashes
    return dict(counts, completion_sha=digest)


def dev(root):
    data = {}
    for key in "ABC":
        path = root / ("dev" + key)
        summaries = read(path / "report/dev.json")
        counts = Counter()
        for ds, stats in summaries.items():
            p = path / "prompt" / (ds + ".jsonl")
            assert sha(p) == sha(root / "devA/prompt" / p.name)
            assert stats["n"] == 128
            counts.update(stats)
        assert counts["n"] == 512
        data[key] = dict(splits=summaries, total=counts)
    return data


def aggregate(label, reports, path):
    fields = [
        *SYSTEMS,
        "raw",
        "acoustic4",
        "acoustic5",
        "official",
        "four",
        "edited",
        "placebo",
        "fifth",
        "freeze4",
        "edit_only",
        "oracle4",
        "oracle5",
        "read_archive",
        "read4",
        "read_placebo",
        "read5",
    ]
    gaps = ["four-fifth", "placebo-fifth", "four-placebo", "read4-read5", "read_placebo-read5"]
    cols = ["prompt", "dataset", "metric", "utterances", "units"]
    cols.extend(k + "_errors" for k in fields)
    cols.extend(k + "_pct" for k in fields)
    cols.extend(
        "_minus_".join(reversed(k.split("-"))) + suffix
        for k in gaps
        for suffix in ("_net_errors", "_delta_pp", "_ci_low", "_ci_high")
    )
    data = []
    for mode, report in reports.items():
        for ds, info in report["combined"].items():
            metric = "MER" if ds in MIX or ds == "Mixed" else "WER"
            data.append(
                [
                    mode,
                    ds,
                    metric,
                    info["n"],
                    info["units"],
                    *[info["errors"][k] for k in fields],
                    *[round(info["rates"][k], 6) for k in fields],
                    *[
                        v
                        for k in gaps
                        for v in (
                            info["contrasts"][k]["errors"],
                            round(info["contrasts"][k]["pp"], 6),
                            *[round(c, 6) for c in info["ci"][k]],
                        )
                    ],
                ]
            )
    write_csv(path / (label + "-metrics.csv"), cols, data)


def extend_table(label, report, dest):
    original = X / "alimeeting/package/table2.csv"
    assert sha(original) == "30c75a35b496d525e7dd57690f34232d58caf1fc5b9e3636d29c3073c693debf"
    with original.open(encoding="utf-8-sig") as src:
        header, *rows = csv.reader(src)
    assert len(header) == 12 and {r[0] for r in rows} == set(TESTS)
    cols = [
        "REFLECT hyp 四路重放 (%)",
        "五路加原稿 (%)",
        "五路加 Llama 纠错稿 (%)",
        "五路纠错减四路 (百分点)",
        "五路纠错减五路原稿 (百分点)",
        "直接纠错 (%)",
        "READ 四路重放 (%)",
        "READ 五路加原稿 (%)",
        "READ 五路加纠错稿 (%)",
    ]
    extended = []
    for row in rows:
        if row[0] not in report["splits"]:
            continue
        info = report["combined"][row[0]]
        rates = info["rates"]
        for i, k in zip([3, 4, 5, 6, 7, 9], [*SYSTEMS, "read_archive", "official"], strict=True):
            assert abs(float(row[i].split("/")[0]) - rates[k]) <= 0.005001, (row[0], k, rates[k], row[i])
        extended.append(
            [
                *row,
                *[round(rates[k], 4) for k in ("four", "placebo", "fifth")],
                *[round(info["contrasts"][k]["pp"], 4) for k in ("four-fifth", "placebo-fifth")],
                *[round(rates[k], 4) for k in ("edited", "read4", "read_placebo", "read5")],
            ]
        )
    assert len(extended) == len(report["splits"])
    write_csv(dest / (label + "-table2.csv"), [*header, *cols], extended)


def overview(label, reports, path):
    # Compact human-facing companion to the full-precision machine-readable export.
    data = []
    for mode, report in reports.items():
        for ds, x in report["combined"].items():
            metric = "MER" if ds in MIX or ds == "Mixed" else "WER"
            a = x["contrasts"]["four-fifth"]
            b = x["contrasts"]["placebo-fifth"]
            c = x["contrasts"]["four-placebo"]
            assert a["errors"] == b["errors"] + c["errors"]
            data.append(
                [
                    mode,
                    ds,
                    metric,
                    x["n"],
                    x["units"],
                    *[round(x["rates"][k], 5) for k in ("official", "four", "edited", "placebo", "fifth")],
                    a["errors"],
                    c["errors"],
                    b["errors"],
                    round(a["pp"], 5),
                    *[round(v, 5) for v in x["ci"]["four-fifth"]],
                    round(b["pp"], 5),
                    *[round(v, 5) for v in x["ci"]["placebo-fifth"]],
                    *[round(x["rates"][k], 5) for k in ("read4", "read_placebo", "read5")],
                ]
            )
    write_csv(
        path / (label + "-overview.csv"),
        [
            "提示",
            "数据集",
            "指标",
            "句数",
            "参考单位",
            "原表%",
            "四路%",
            "直接纠错%",
            "加原稿%",
            "加纠错稿%",
            "总错数变化",
            "加原稿错数变化",
            "纠错净错数变化",
            "总变化(百分点)",
            "总变化95%下界",
            "总变化95%上界",
            "纠错净变化(百分点)",
            "净变化95%下界",
            "净变化95%上界",
            "READ四路%",
            "READ加原稿%",
            "READ加纠错稿%",
        ],
        data,
    )


def gaps(label, paths, items, dest):
    expected = {(m, ds, u, str(pos), t) for m, ds, u, pos, t, *_ in items}
    seen = set()
    data = []
    for mode, root in paths.items():
        with (root / "report" / (label + "-gaps.csv")).open(encoding="utf-8-sig") as src:
            reader = csv.DictReader(src)
            assert reader.fieldnames == GAP_COLUMNS
            for row in reader:
                key = (mode,) + tuple(row[k] for k in GAP_COLUMNS[:5])
                assert key not in seen and key[:-1] in expected
                seen.add(key)
                if row["delta_cost"]:
                    change = sum(float(row[k]) for k in GAP_COLUMNS[-4:-1])
                    assert abs(change - float(row["delta_cost"])) < 1e-7
                else:
                    assert row["alternatives"] == "0"
                data.append(
                    [
                        mode,
                        *[float(row[x]) if x in GAP_COLUMNS[-4:] and row[x] else row[x] for x in GAP_COLUMNS],
                    ]
                )
    assert seen == {(*key, branch) for key in expected for branch in ("four", "placebo", "fifth")}
    write_csv(dest / (label + "-gaps.csv"), ["prompt", *GAP_COLUMNS], data)


def paired_counts(c, a):
    """Pair final hypotheses by utterance, even if the rank files were processed in different orders."""

    def points(path):
        result = {}
        with path.open() as stream:
            for row in map(json.loads, stream):
                uid, errors = row["id"], row["errors"]
                assert uid not in result
                result[uid] = (row["group"], row["units"], errors["four"], errors["placebo"], errors["fifth"])
        return result

    primary, alternate = points(c), points(a)
    assert primary.keys() == alternate.keys()
    groups = {}
    for uid, item in primary.items():
        assert item[:4] == alternate[uid][:4]
        group, units, four, placebo, fifth = item
        groups.setdefault(group, Counter()).update(
            units=units, four=four, placebo=placebo, A=alternate[uid][-1], C=fifth
        )
    return groups


def sensitivity(paths, reports):
    """Post hoc checks for dependence on SPGI and the change of prompt."""
    pairs = (("four", "C"), ("placebo", "C"), ("placebo", "A"), ("A", "C"))
    english = [d for d in TESTS if d not in MIX]
    sets = {
        "English": english,
        "English-without-SPGI": [d for d in english if d != "SPGI-val"],
        "SPGI-val": ["SPGI-val"],
        "LibriSpeech": list(TESTS[:2]),
        "Mixed": list(MIX[:-1]),
        ALI: [ALI],
    }
    grouped = {ds: paired_counts(*(paths[k] / "report" / (ds + ".jsonl") for k in "CA")) for ds in TESTS}
    result = {}
    for label, parts in sets.items():
        strata = [grouped[d] for d in parts]
        totals = Counter()
        for groups in strata:
            for item in groups.values():
                totals.update(item)
        ci = intervals(strata, pairs)
        for mode in "CA":
            combined = reports[mode]["combined"]
            assert totals[mode] == sum(combined[d]["errors"]["fifth"] for d in parts)
            if label in combined:
                assert ci["placebo-" + mode] == combined[label]["ci"]["placebo-fifth"]
        result[label] = dict(parts=parts, counts=totals, ci=ci)
    return result


def pack(root, ls_only):
    datasets = TESTS[:2] if ls_only else TESTS
    label = "LS-clean_LS-other" if ls_only else "all"
    paths = {key: root / ("run" + key) for key in ("C", "A")}
    summaries = {key: read(p / "report" / f"{label}.json") for key, p in paths.items()}
    words = {key: read(p / "report" / f"{label}-words.json") for key, p in paths.items()}
    assert all(s["prompt"] == key for key, s in summaries.items())
    common = {}
    for ds in datasets:
        for key in paths:
            r = summaries[key]["splits"][ds]
            assert r["diagnostics"]["fresh"] == r["n"]
        for key in ("official", "four", "placebo", "read_archive", "read4", "read_placebo", "oracle4"):
            assert len({s["combined"][ds]["errors"][key] for s in summaries.values()}) == 1
        common[ds] = joint(ds, paths["A"], paths["C"])
    # Publish no reference or transcript excerpts. Local per-occurrence files remain in report/.
    items = []
    for mode, info in summaries.items():
        for ds, result in info["splits"].items():
            for t in result.pop("targets"):
                h = t["hits"]
                items.append(
                    [
                        mode,
                        ds,
                        t["id"],
                        t["index"],
                        t["target"],
                        t["other_sense"],
                        t["any4"],
                        *[
                            h[k]
                            for k in (
                                *SYSTEMS,
                                "official",
                                "four",
                                "edited",
                                "placebo",
                                "fifth",
                                "read4",
                                "read5",
                                "freeze4",
                            )
                        ],
                    ]
                )
    dest = root / "release"
    dest.mkdir(exist_ok=True)
    extend_table(label, summaries["C"], dest)
    aggregate(label, summaries, dest)
    overview(label, summaries, dest)
    gaps(label, paths, items, dest)
    write_csv(
        dest / (label + "-targets.csv"),
        [
            "prompt",
            "dataset",
            "id",
            "position",
            "target",
            "other_sense",
            "any4",
            *SYSTEMS,
            "official",
            "four",
            "edited",
            "placebo",
            "fifth",
            "read4",
            "read5",
            "freeze4",
        ],
        sorted(items),
    )
    save(
        dest / (label + "-summary.json"),
        dict(
            inputs={ds: read(root / "base" / (ds + ".meta.json")) for ds in datasets},
            controls=common,
            generations={
                mode: {ds: generation_receipt(path, ds, summaries[mode]["splits"][ds]) for ds in datasets}
                for mode, path in paths.items()
            },
            dev=dev(root),
            sensitivity={} if ls_only else sensitivity(paths, summaries),
            reports=summaries,
            words=words,
        ),
    )
    print("verified", label, sum(x["n"] for x in summaries["C"]["splits"].values()), "per prompt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--ls-only", action="store_true")
    args = p.parse_args()
    pack(args.root, args.ls_only)
