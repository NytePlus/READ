# 实验目的：仅用 Python 标准库从公开计数重算四路、原稿及纠错稿的差值，逐项核对目标词和分差。
# Per prompt | rows | utterances | LS occurrences | all occurrences
# Complete   | 8    | 95,331     | 23             | 25
"""Check the published counts and CSVs without the cluster, a reference transcript or a GPU."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

LS = ("LS-clean", "LS-other")
GROUPS = {
    "LibriSpeech": LS,
    "English": (*LS, "TEDLIUM3-test", "SWBD-Hub5", "SPGI-val"),
    "Mixed": ("ASRU-test", "TALCS-test"),
}
ASR = ("large-v3", "medium", "nemo", "omni")


def close(a, b):
    assert abs(float(a) - float(b)) < 1e-6, (a, b)


def verify(root, ls_only=False):
    tag = "LS-clean_LS-other" if ls_only else "all"

    def table(name):
        with (root / f"{tag}-{name}.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert rows and all(None not in r and None not in r.values() for r in rows)
        return rows

    data = json.loads((root / f"{tag}-summary.json").read_text(encoding="utf-8"))
    expected = LS if ls_only else (*GROUPS["English"], *GROUPS["Mixed"], "AliMeeting-test-near")
    assert set(expected) == data["inputs"].keys() == data["controls"].keys()
    n = sum(d["counts"]["utts"] for d in data["inputs"].values())
    assert n == (5559 if ls_only else 95331)
    assert all(len(bytes.fromhex(h)) == 32 for h in data["controls"].values())
    seen = set()
    metrics = table("metrics")
    summary = table("overview")
    for r, s in zip(metrics, summary, strict=True):
        k, ds = r["prompt"], r["dataset"]
        assert (k, ds) not in seen and (k, ds) == (s["提示"], s["数据集"])
        seen.add((k, ds))
        split = data["reports"][k]["splits"]
        result = data["reports"][k]["combined"][ds]
        parts = [split[d] for d in GROUPS.get(ds, [ds])]
        units = sum(p["units"] for p in parts)
        assert units == int(r["units"]) == result["units"] == int(s["参考单位"])
        assert sum(p["n"] for p in parts) == int(r["utterances"]) == result["n"] == int(s["句数"])
        errors = result["errors"]
        for key, num in errors.items():
            assert num == sum(p["errors"][key] for p in parts) == int(r[key + "_errors"])
            close(100 * num / units, r[key + "_pct"])
        for key, x in result["contrasts"].items():
            before, after = key.split("-")
            delta = errors[after] - errors[before]
            assert delta == x["errors"] == x["added"] - x["saved"]
            close(x["pp"], 100 * delta / units)
            prefix = f"{after}_minus_{before}"
            if prefix + "_net_errors" in r:
                assert delta == int(r[prefix + "_net_errors"])
                close(x["pp"], r[prefix + "_delta_pp"])
                for suffix, v in zip(("low", "high"), result["ci"][key], strict=True):
                    close(v, r[prefix + "_ci_" + suffix])
        assert errors["fifth"] - errors["four"] == int(s["总错数变化"])
        assert errors["fifth"] - errors["placebo"] == int(s["纠错净错数变化"])
        assert errors["placebo"] - errors["four"] == int(s["加原稿错数变化"])
        for p in parts:
            counts = data["inputs"][p["dataset"]]["counts"]
            assert p["n"] == p["diagnostics"]["fresh"] == counts["utts"] == sum(p["format"].values())
            assert p["errors"]["official"] == counts["errors"]
            gen = data["generations"][k][p["dataset"]]
            assert gen["utterances"] == p["n"] and 0 <= gen["output_tokens"] <= 384 * p["n"]
            assert (
                gen["cutoffs"] == p["format"].get("cutoff", 0)
                and len(bytes.fromhex(gen["completion_sha"])) == 32
            )
            for field in ("four", "placebo", "read4", "read_placebo", *ASR):
                assert p["errors"][field] == data["reports"]["C"]["splits"][p["dataset"]]["errors"][field]
    assert len(seen) == (6 if ls_only else 22)
    with (root / f"{tag}-table2.csv").open(encoding="utf-8-sig") as src:
        header, *rows = csv.reader(src)
    assert {r[0] for r in rows} == set(expected)
    if not ls_only:
        old = io.StringIO(newline="")
        csv.writer(old).writerows([r[:12] for r in [header, *rows]])
        assert (
            hashlib.sha256(old.getvalue().encode("utf-8-sig")).hexdigest()
            == "30c75a35b496d525e7dd57690f34232d58caf1fc5b9e3636d29c3073c693debf"
        )
    for r in rows:
        c = data["reports"]["C"]["combined"][r[0]]
        rates = c["rates"]
        appended = [rates[k] for k in ("four", "placebo", "fifth")]
        appended.extend(c["contrasts"][k]["pp"] for k in ("four-fifth", "placebo-fifth"))
        appended.extend(rates[k] for k in ("edited", "read4", "read_placebo", "read5"))
        for shown, value in zip(r[12:], appended, strict=True):
            close(shown, round(value, 4))
    words = table("targets")
    occurrences = {}
    for r in words:
        key = tuple(r[k] for k in ("prompt", "dataset", "id", "position"))
        assert key not in occurrences
        occurrences[key] = r
        assert int(r["any4"]) == max(int(r[k]) for k in ASR)
    assert len(words) == (46 if ls_only else 50)
    for mode in "CA":
        rows = [r for r in words if r["prompt"] == mode]
        ls = [r for r in rows if r["dataset"] in LS]
        assert len(ls) == 23 and len({r["id"] for r in ls}) == 22
        for scope, subset in [
            ("LibriSpeech", ls),
            ("LS-intended", [r for r in ls if not r["other_sense"]]),
            ("all", rows),
        ]:
            if ls_only and scope == "all":
                continue
            stats = data["words"][mode][scope]
            assert len(subset) == stats["total"]["n"]
            assert {r["target"] for r in subset} == stats["by_word"].keys()
            for word, w in [("", stats["total"]), *stats["by_word"].items()]:
                members = [r for r in subset if not word or r["target"] == word]
                for field in (
                    "any4",
                    *ASR,
                    "official",
                    "four",
                    "placebo",
                    "edited",
                    "fifth",
                    "read4",
                    "read5",
                    "freeze4",
                ):
                    assert sum(int(r[field]) for r in members) == w[field]
    seen = set()
    for g in table("gaps"):
        key = tuple(g[k] for k in ("prompt", "dataset", "id", "position"))
        r = occurrences[key]
        assert g["target"] == r["target"] and g["hit"] == r[g["branch"]]
        assert (key, g["branch"]) not in seen
        seen.add((key, g["branch"]))
        if int(g["alternatives"]):
            close(
                sum(float(g[k]) for k in ("delta_acoustic", "delta_weighted_nll", "delta_length_guard")),
                g["delta_cost"],
            )
            assert float(g["delta_cost"]) >= 0
        else:
            assert g["delta_cost"] == ""
    assert len(seen) == 3 * len(words)
    if not ls_only:
        for ds, entry in data["sensitivity"].items():
            parts, counts = entry["parts"], entry["counts"]
            if ds == "English-without-SPGI":
                assert set(parts) == set(GROUPS["English"]) - {"SPGI-val"}
            else:
                assert set(parts) == set(GROUPS.get(ds, [ds]))
            primary = data["reports"]["C"]["splits"]
            assert counts["units"] == sum(primary[d]["units"] for d in parts)
            for col in ("four", "placebo"):
                assert counts[col] == sum(primary[d]["errors"][col] for d in parts)
            for k in "CA":
                results = data["reports"][k]
                assert counts[k] == sum(results["splits"][d]["errors"]["fifth"] for d in parts)
                if ds in results["combined"]:
                    assert entry["ci"]["placebo-" + k] == results["combined"][ds]["ci"]["placebo-fifth"]
            assert set(entry["ci"]) == {"four-C", "placebo-C", "placebo-A", "A-C"}
            for lo, hi in entry["ci"].values():
                assert lo <= hi
        stages = ("geometry_prefix", "cap", "existing", "novel")
        by_split = {r["dataset"]: r for r in table("effects")}
        assert by_split.keys() == data["reports"]["C"]["combined"].keys()
        for ds, r in by_split.items():
            c = data["reports"]["C"]["combined"][ds]
            assert int(r["four"]) == c["errors"]["four"]
            for branch in ("placebo", "fifth"):
                assert int(r[branch + "_novel"]) == c["errors"][branch]
            previous = 0
            for stage in stages:
                diff = int(r["fifth_" + stage]) - int(r["placebo_" + stage])
                assert diff - previous == int(r["net_" + stage])
                previous = diff
            assert previous == c["contrasts"]["placebo-fifth"]["errors"]
            if ds in GROUPS:
                for col in r.keys() - {"dataset"}:
                    assert int(r[col]) == sum(int(by_split[key][col]) for key in GROUPS[ds])
        step_hits = table("word-effects")
        assert len(step_hits) == 25
        for r in step_hits:
            original = occurrences[("C", r["dataset"], r["id"], r["position"])]
            assert all(r[k] == original[k] for k in ("target", "four"))
            for key in ("placebo", "fifth"):
                assert r[key + "_novel"] == original[key]
    print(
        f"OK: {n:,} utterances per prompt, {len(metrics)} rows, {len(words)} target rows, {len(seen)} margins"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?", default=Path(__file__).resolve().parent.parent / "table2_fifth"
    )
    parser.add_argument("--ls-only", action="store_true")
    args = parser.parse_args()
    verify(args.path, args.ls_only)
