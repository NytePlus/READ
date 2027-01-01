# Recompute every numerical table and the headline contrasts from public aggregates without model or transcript access.
# Report     Chapters   Numeric tables   Test corpora
# REFLECT    8          13               4

import csv
import json
import re
from pathlib import Path
from statistics import median

PAPER = Path("docs/rescore-risk")
DS = ["LS-clean", "LS-other", "ASRU-test", "TALCS-test"]


def main():
    raw = (PAPER / "README.md").read_text()
    r = json.loads((PAPER / "results.json").read_text())
    assert len(raw.split("<!-- page -->")) == 8
    tables = [s.splitlines()[2:] for s in raw.split("\n\n") if s.startswith("|")]
    assert len(tables) == 13
    checked = set()
    numbers = 0

    def row(ix, num, expected, start=1):
        nonlocal numbers
        cells = tables[ix][num].strip("|").split("|")[start:]
        text = " ".join(cells).replace(",", "").replace("−", "-")
        found = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        assert len(found) == len(expected), (ix, num, found, expected)
        for s, v in zip(found, expected, strict=True):
            n = len(s.split(".")[1]) if "." in s else 0
            assert abs(float(s) - v) < 0.500001 * 10 ** (-n), (ix, num, s, v)
            numbers += 1
        checked.add((ix, num))

    def headline(value, precision=0):
        text = f"{value:,.{precision}f}"
        assert text in raw, text

    results = r["summary"]
    contrasts = r["contrasts"]
    area = []
    locked = []
    for j, ds in enumerate(DS):
        a = results[ds]
        g = a["geom"]
        x = a["scores"]
        p = a["paired"]
        h = contrasts[ds]
        values = [g[k] for k in ("bayes", "opt", "sentence", "segment", "full")]
        limit = values[0] - values[-1]
        row(0, j, [*values, limit])
        area.append(100 * (g["bayes"] - g["opt"]) / limit)
        locked.append(100 * (g["segment"] - g["full"]) / limit)
        assert (
            g["bayes"]
            >= g["opt"]
            >= g["sentence"]
            >= g["segment"]
            >= g["pareto"]
            >= g["full"]
        )
        assert sum(r["checks"][ds]["parts"]) == limit
        row(
            2,
            j,
            [100 * x[k] / g["units"] for k in ("B", "asr", "single", "mix")]
            + p["mix_vs_single"]["ci95"],
        )
        row(
            3,
            j,
            [
                a["mix_vs_segment"]["better"],
                a["mix_vs_segment"]["saved"],
                p["mix"]["saved"],
                p["mix"]["added"],
            ],
        )
        z = h["splice"]
        row(
            4,
            j,
            [
                z[k]
                for k in [
                    "new",
                    "real_gain",
                    "coverage",
                    "used_coverage",
                    "corrected_old_gap",
                    "damage",
                ]
            ]
            + [z["F"]["diff"]],
        )
        assert (
            z["F"]["diff"] == z["damage"] - z["used_coverage"] - z["corrected_old_gap"]
        )
        assert z["coverage"] + z["F"]["diff"] == z["F"]["regret5"] - z["F"]["regret4"]
        assert z["F"]["K5"] == x["mix"] and z["F"]["K4"] == x["mix4"]
        assert z["used_coverage"] <= z["coverage"]
    headline(max(area), 2)
    headline(min(locked), 2)
    headline(max(locked), 2)
    headline(sum(results[n]["mix_vs_segment"]["better"] for n in DS))
    headline(sum(results[n]["geom"]["n"] for n in DS))
    differences = []
    for j, ds in enumerate(DS[2:]):
        h = contrasts[ds]
        a, b, c, d = h["factorial"]
        for pos, (base, adapt, key) in enumerate(
            [(a, b, "shared_dynamic"), (c, d, "local_dynamic")]
        ):
            row(1, j * 2 + pos, [base, adapt, adapt - base, *h["ci"][key]["ci95"]], 2)
        assert h["ci"]["interaction"]["diff"] == (d - c) - (b - a)
        z = h["splice"]
        ops = z["edits"]["F"]
        row(5, j, [ops["switches"], *ops["delta"][1:4], *h["ci"]["F_expand"]["ci95"]])
        assert sum(ops["delta"][1:4]) == z["F"]["diff"]
        assert z["used_coverage"] <= z["coverage"]
        headline(100 * z["used_coverage"] / z["coverage"], 1)
        hit, edit = h["F_loss"]["hit"], h["F_loss"]["edit"]
        extra = hit["errors"] - edit["errors"]
        misses = hit["miss"] - edit["miss"]
        bites = hit["severity"] - edit["severity"]
        row(7, j, [hit["errors"], edit["errors"], misses, bites, extra])
        assert extra == misses + bites
        differences.append(extra)
    headline(sum(differences))
    headline(100 * bites / extra, 1)
    cf = contrasts["zh-en"]["oof"]["F"]["totals"]
    for k, mode in enumerate([1, 0]):
        aa, tt = [cf[n][mode] for n in ("ASRU-dev", "TALCS-dev")]
        row(6, k, [aa[1], tt[1], aa[1] + tt[1], aa[0] + tt[0]])
    repeated = contrasts["zh-en"]["repeated"]
    trials = repeated["records"]
    seed, edits, misses, asru, talcs, pooled = zip(*trials, strict=True)
    assert list(seed) == list(range(700, 750)) and repeated["n"] == len(seed)
    assert all(a + b == t for a, b, t in zip(asru, talcs, pooled, strict=True))
    assert all(m < 0 for m in misses) and repeated["more_hits"] == len(seed)
    assert repeated["conflict"] == repeated["worse_edits"] == sum(e > 0 for e in edits)
    assert (
        repeated["opposite"]
        == sum(a < 0 < b for a, b in zip(asru, talcs, strict=True))
        == len(seed)
    )
    assert repeated["F_wins"] == sum(t < 0 for t in pooled)
    assert repeated["ties"] == sum(t == 0 for t in pooled)
    assert list(trials[seed.index(704)][3:5]) == r["value"]["oof"]["delta"]
    assert list(trials[seed.index(727)][1:3]) == [
        sum(w[1][j] - w[0][j] for w in cf.values()) for j in [0, 1]
    ]
    for phrase in [
        f"{len(seed)} 次分组五折",
        f"多命中 {-max(misses)} 至 {-min(misses)} 句，其中 {repeated['conflict']} 次总错增加",
        f"中位数为 +{median(edits):g}，范围为 −{-min(edits)} 至 +{max(edits)}",
        f"F 赢 {repeated['F_wins']} 次，总错差范围为 −{-min(pooled)} 至 +{max(pooled)}",
    ]:
        assert phrase in raw, phrase
    for j, shares in enumerate(r["transfer"]["model"]["shares"]):
        row(8, j, [v * 100 for v in shares])
    for j, key in enumerate(["SS", "SD", "fixed", "DD", "swap"]):
        cols = []
        for i, n in enumerate(DS[2:]):
            if key == "fixed":
                a = r["decompose"][n]["fixed"]
                cols.extend([a["alpha"], a["domain"]])
            else:
                cols.extend(
                    [
                        r["transfer"]["model"]["params"][key][i]["alpha"],
                        r["transfer"]["test"][n]["errors"][key],
                    ]
                )
        row(9, j, cols)
    for key in ["relative_only", "strength_only"]:
        headline(-r["decompose"]["TALCS-test"]["ci"][key]["diff"])
    for i, name in enumerate(["dev", "oof", "test"]):
        s = r["value"][name]
        row(10, i, [*s["pp"], s["boundary"] * 100, s["proportion"] * 100, s["pooled"]])
    dev = r["value"]["dev"]
    headline(
        sum(
            w * v
            for w, v in zip(
                [s["proportion"], 1 - s["proportion"]], dev["pp"], strict=True
            )
        ),
        3,
    )
    headline(s["domain_gain"])
    headline(s["oracle_gain"])
    headline(100 * s["fraction"], 1)
    v = r["repetition"]["TALCS-test"]
    for j, q in enumerate(v["severe"]):
        e, s, i, d = q["esid"]
        assert q["flag"] and s + i + d == e
        row(11, j, [q["reference"], q["hypothesis"], q["distinct"], s, i, d, e])
    for j, method in enumerate(["F", "local_F", "J", "local_J"]):
        all_, tail, rest = [
            v["comparison"][t][method] for t in ["all", "flagged", "rest"]
        ]
        assert all_["diff"] == tail["diff"] + rest["diff"]
        row(
            12,
            j,
            [
                v["native_total"] + all_["diff"],
                all_["diff"],
                tail["diff"],
                rest["diff"],
                *rest["ci95"],
            ],
        )
    headline(100 * tail["diff"] / all_["diff"], 1)
    headings = re.findall(r"^## (.+)$", raw, flags=re.M)
    assert len(headings) == 8
    a = contrasts["ASRU-test"]["ci"]
    t = contrasts["TALCS-test"]["ci"]
    dd = r["decompose"]["TALCS-test"]["ci"]
    vv = r["value"]
    assert vv["dev"]["pooled"] < 0 < vv["test"]["pooled"]
    assert all(x["pp"][0] < 0 < x["pp"][1] for x in (vv["dev"], vv["oof"], vv["test"]))
    assert vv["dev"]["proportion"] > vv["dev"]["boundary"] > vv["test"]["proportion"]
    for title, nums in zip(
        headings,
        [
            [f"{max(area):.2f}%"],
            [-a["shared_dynamic"]["diff"], -a["local_dynamic"]["diff"]],
            [results["TALCS-test"]["paired"]["mix_vs_single"]["diff"]],
            [-a["F_expand"]["diff"], t["F_expand"]["diff"]],
            [sum(differences)],
            [-dd["relative_only"]["diff"], -dd["strength_only"]["diff"]],
            [],
            [-all_["diff"], -tail["diff"]],
        ],
        strict=True,
    ):
        for number in nums:
            expected = number if isinstance(number, str) else f"{number:,}"
            assert expected in title, (title, number)
    assert all(
        r["repetition"]["TALCS-test"]["comparison"]["flagged"][k]["diff"]
        == tail["diff"]
        for k in ("F", "J", "local_F", "local_J")
    )
    assert checked == {(i, j) for i, t in enumerate(tables) for j in range(len(t))}
    with (PAPER / "metrics.csv").open() as f:
        lines = list(csv.DictReader(f))
    assert len(lines) == sum(len(results[n]["scores"]) for n in DS)
    for item in lines:
        a = results[item["dataset"]]
        e = a["scores"][item["method"]]
        assert (
            e == int(item["errors"])
            and abs(100 * e / a["geom"]["units"] - float(item["rate_percent"])) < 1.0e-7
        )
    print(
        "Tables",
        len(tables),
        "rows",
        len(checked),
        "values",
        numbers,
        "CSV",
        len(lines),
    )


if __name__ == "__main__":
    main()
