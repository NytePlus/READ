# Check every numerical table in the report and all CSV error totals against the public JSON without private caches.
# Table type  Tables  Test sets
# Numerical   22      4
import json
import csv
from pathlib import Path
import re

PAPER = Path("docs/rescore-risk")
DS = ["LS-clean", "LS-other", "ASRU-test", "TALCS-test"]


def main():
    r = json.loads((PAPER / "results.json").read_text())
    tables = [
        block.splitlines()[2:]
        for block in (PAPER / "README.md").read_text().split("\n\n")
        if block.startswith("|")
    ]
    checked = set()
    count = 0

    def row(index, number, expected, offset=1):
        nonlocal count
        cells = tables[index][number].strip("|").split("|")[offset:]
        actual = re.findall(
            r"[-+]?\d+(?:\.\d+)?", " ".join(cells).replace(",", "").replace("−", "-")
        )
        assert len(expected) == len(actual), (index, number, expected, actual)
        for s, v in zip(actual, expected, strict=True):
            digits = len(s.split(".")[1]) if "." in s else 0
            assert abs(float(s) - v) < 0.500001 * 10 ** (-digits), (index, number, s, v)
            count += 1
        checked.add((index, number))

    for i, line in enumerate(tables[2]):
        ds = line.split("|")[1].strip()
        if ds in ("ASRU", "TALCS"):
            ds += "-test"
        info = r["provenance"][ds]
        row(2, i, [info[k] for k in ("n", "units", "disputed", "groups")])
    for j, n in enumerate(DS):
        lg = "en" if j < 2 else "zh-en"
        v = r["summary"][n]
        s = v["scores"]
        g = v["geom"]
        b = g["bayes"]
        u = g["units"]
        row(0, j, [100 * b / u, b - g["opt"], b - s["mix"], 100 * s["mix"] / u])
        seq = [g[k] for k in ("bayes", "opt", "sentence", "segment", "pareto", "full")]
        row(3, j, seq)
        row(4, j, [a - z for a, z in zip(seq, seq[1:])] + [b - g["full"]])
        row(6, j, [g["four"], g["short"], g["full"], g["short"] - g["full"]])
        row(
            7,
            j,
            [b]
            + [
                s[k] - b
                for k in (
                    "original_utterance",
                    "original_segment",
                    "original_length",
                    "domain_constant",
                )
            ],
        )
        w = r["evidence"][lg]["sets"][n]
        row(11, j, [w["bayes"]["raw_nll"], w["bayes"]["nll"], 0, w["edit"]["nll"]])
        row(12, j, [b, s["raw_asr"], s["asr"], r["checks"][n]["historical"], s["mix"]])
        row(13, j, [s[k] for k in ("native", "identity", "single", "raw", "mix")])
        wh = v["where"]
        row(
            15,
            j,
            [wh[k]["diff"] for k in ("no_room", "scalar", "blocked")]
            + [s["mix"] - b, 100 * wh["no_room"]["n"] / g["n"]],
        )
        row(
            16,
            j,
            [v["mix_vs_segment"][k] for k in ("better", "saved", "added", "diff")],
        )
        p = v["paired"]["mix"]
        row(19, j, [p["saved"], p["added"], p["pp"], *p["ci95"], *p["ci9875"]])
        m = r["fit-fusion-" + lg]["estimates"][n]
        row(
            20,
            j,
            [
                m["diff_pp"][0],
                m["diff_pp"][-1],
                m["improved"],
                *v["paired"]["mix_vs_native"]["ci95"],
            ],
        )
    for j, label in enumerate(["help", "harm"]):
        ex = r["diagnostics"]["TALCS-test"]["illustrations"][label]
        row(
            5,
            j,
            [ex[k] for k in ["delta_R", "delta_L", "delta_B", "credit", "delta_mix"]]
            + ex["errors"],
        )
    for j, (lg, kind) in enumerate(
        [("en", "train"), ("en", "oof"), ("zh-en", "train"), ("zh-en", "oof")]
    ):
        z = r["refit"][lg]["result"]
        row(8, j, [z[k][kind] for k in ["constant", "utterance", "segment", "length"]])
    domains = r["shift"]["segment"]["rows"]
    for j, z in enumerate(domains):
        row(
            9,
            j,
            [100 * z[k] / sum(y[k] for y in domains) for k in ("u", "v")]
            + [z["train"], z["held"]],
        )
    for j, m in enumerate(("domain_constant", "domain_length")):
        d = r["diagnostics"]["ASRU-test"]["edits"][m]
        row(10, j, d[1:4] + [d[0]])
    tr = r["transfer"]
    for j, shares in enumerate(tr["model"]["shares"]):
        row(17, j, [100 * t for t in shares])
    for j, k in enumerate(["SS", "SD", "fixed", "DD", "swap"]):
        items = []
        for i, n in enumerate(DS[2:]):
            if k == "fixed":
                q = r["decompose"][n]["fixed"]
                items.extend([q["alpha"], q["domain"]])
            else:
                items.extend(
                    [tr["model"]["params"][k][i]["alpha"], tr["test"][n]["errors"][k]]
                )
        row(18, j, items)
    for j, v in enumerate([tr["test"]["TALCS-test"], tr["disjoint"]]):
        row(21, j, [v["errors"][k] for k in ("SS", "DD")])
    a = r["isolate"]["errors"]
    row(21, 2, [a["five_SS"], a["five_DD"]])
    row(21, 3, [r["balance"]["restored"]["grouped"]])
    row(22, 0, [a["four_" + k] for k in ("base", "SS", "DD", "single_d")], 0)
    for j, label in enumerate(("dev", "oof", "test")):
        v = r["value"][label]
        row(23, j, [*v["pp"], 100 * v["boundary"], 100 * v["proportion"], v["pooled"]])
    assert len(tables) == 25
    assert checked == {
        (i, j)
        for i, rows in enumerate(tables)
        if i not in (1, 14, 24)
        for j in range(len(rows))
    }
    with (PAPER / "metrics.csv").open() as f:
        lines = list(csv.DictReader(f))
    assert len(lines) == sum(len(r["summary"][d]["scores"]) for d in DS)
    for line in lines:
        v = r["summary"][line["dataset"]]
        e = v["scores"][line["method"]]
        assert int(line["errors"]) == e
        assert abs(float(line["rate_percent"]) - 100 * e / v["geom"]["units"]) < 1e-7
    print(
        "Tables",
        len({i for i, _ in checked}),
        "rows",
        len(checked),
        "numbers",
        count,
        "CSV",
        len(lines),
    )


if __name__ == "__main__":
    main()
