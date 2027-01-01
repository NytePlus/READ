"""Cross-check the published tables with the standard library. No checkpoints or private test data."""

import csv
from pathlib import Path
from unittest import TestCase

BASE = Path(__file__).resolve().parents[1] / "exp/table2_fifth"
COUNTS = {"LS-clean": 2620, "LS-other": 2939, "ASRU-test": 16152, "TALCS-test": 15000}


def table(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


class PublishedTables(TestCase):
    def test_denominators_and_costs(self):
        metrics = table("full05-metrics")
        pairs = {(r["dataset"], r["method"]): r for r in metrics}
        self.assertEqual(len(metrics), len(pairs))
        summary = table("full05-overview")
        self.assertEqual(COUNTS, {r["dataset"]: int(r["n"]) for r in summary})
        self.assertEqual(sum(COUNTS.values()), 36711)
        for row in summary:
            ds = row["dataset"]
            for k in ("baseline", "four", "placebo", "edited", "offline5", "full", "half", "160", "guard5"):
                self.assertEqual(pairs[ds, k]["rate"], row[k + "_pct"])
            self.assertEqual(row["metric"], "WER" if ds.startswith("LS") else "MER")
            for r in (v for (d, _), v in pairs.items() if d == ds):
                self.assertEqual(int(r["n"]), COUNTS[ds])
                self.assertEqual(r["units"], row["units"])
                errors, units = int(r["errors"]), int(r["units"])
                self.assertAlmostEqual(100 * errors / units, float(r["rate"]), places=5)
                if r["sub"] != "":
                    self.assertEqual(errors, sum(int(r[k]) for k in ("sub", "delete", "insert")))
        for category in ("deltas", "components", "halving", "sources"):
            for r in table("full05-" + category):
                ds = r["dataset"]
                delta = int(pairs[ds, r["method"]]["errors"]) - int(pairs[ds, r["control"]]["errors"])
                self.assertEqual(delta, int(r["difference"]))
                self.assertAlmostEqual(100 * delta / int(r["units"]), float(r["pp"]), places=5)
                self.assertLessEqual(int(r["improved"]) + int(r["worse"]), COUNTS[ds])
                self.assertLessEqual(float(r["low"]), float(r["high"]))

    def test_context_and_web(self):
        data = table("full05-context")
        coverage = {r["dataset"]: r for r in table("full05-coverage")}
        for ds, count in COUNTS.items():
            groups = [r for r in data if r["dataset"] == ds and r["group"] != "total"]
            [total] = [r for r in data if r["dataset"] == ds and r["group"] == "total"]
            self.assertEqual(int(total["rows"]), count)
            self.assertEqual(int(coverage[ds]["rows"]), count)
            self.assertLessEqual(
                int(coverage[ds]["raw_asr_utterances"]), int(coverage[ds]["raw_asr_differences"])
            )
            self.assertLessEqual(int(coverage[ds]["tool_change"]), int(coverage[ds]["integrated"]))
            self.assertLessEqual(int(coverage[ds]["tool_changed_transcript"]), int(coverage[ds]["web"]))
            for k in total.keys() - {"dataset", "group"}:
                self.assertEqual(int(total[k]), sum(int(r[k]) for r in groups))
            self.assertEqual(int(total["trimmed"]) - int(total["full"]), int(total["delta"]))
            if ds == "ASRU-test":
                self.assertEqual(int(total["history"]), 0)
        for receipt in table("full05-receipts"):
            ds = receipt["dataset"]
            self.assertEqual(int(receipt["rows"]), COUNTS[ds])
            self.assertEqual(receipt["segments"], coverage[ds]["segments"])
            for key in ("inputs", "predictions", "half_predictions"):
                self.assertRegex(receipt[key], r"^[0-9a-f]{64}$")
        src = table("full05-sources")
        self.assertEqual(len(src), 16)
        self.assertEqual(
            {(r["dataset"], r["method"], r["control"]) for r in src},
            {
                (ds, m, c)
                for ds in COUNTS
                for m, c in (
                    ("full", "history"),
                    ("full", "retrieval"),
                    ("half", "history"),
                    ("full", "none"),
                )
            },
        )
        [lookups] = table("full05-web")
        self.assertEqual(int(lookups["planned"]), sum(int(v["requests"]) for v in coverage.values()))
        self.assertEqual(int(lookups["sent"]), sum(int(lookups[k]) for k in ("ok", "empty", "error")))
        self.assertEqual(
            int(lookups["distinct"]), sum(int(lookups[k]) for k in ("sent", "restricted", "blocked"))
        )

    def test_length_diagnostics(self):
        metrics = {(r["dataset"], r["method"]): r for r in table("full05-metrics")}
        data = table("full05-length")
        self.assertEqual(len(data), 16)
        for row in data:
            ds = row["dataset"]
            a, b = (metrics[ds, row[k]] for k in ("method", "control"))
            self.assertEqual(int(row["rows"]), COUNTS[ds])
            self.assertEqual(int(row["errors_delta"]), int(a["errors"]) - int(b["errors"]))
            self.assertEqual(int(row["deletions_delta"]), int(a["delete"]) - int(b["delete"]))
            self.assertEqual(
                int(row["empty_after"]) - int(row["empty_before"]),
                int(row["to_empty"]) - int(row["from_empty"]),
            )
            self.assertEqual(
                int(row["shorter_nonempty"]),
                sum(int(row[k]) for k in ("longer_helps", "longer_ties", "longer_hurts")),
            )
            n = [
                int(row[k])
                for k in (
                    "shorter_nonempty",
                    "longer_helps",
                    "helps_and_read_prefers_long",
                    "helps_read_long_fewer_tokens",
                    "helps_read_long_fewer_tokens_higher_average",
                )
            ]
            self.assertEqual(n, sorted(n, reverse=True))

    def test_utterance_vs_keyword(self):
        dev = table("bayes05-positions")
        self.assertEqual(
            (len(dev), len({r["number"] for r in dev}), len({r["target"] for r in dev})), (25, 24, 13)
        )
        overlap = {int(r["display_index"]): r for r in table("full05-overlap")}
        self.assertEqual((len(overlap), len({r["number"] for r in overlap.values()})), (23, 22))
        for i, record in overlap.items():
            for k in ("target", "number"):
                self.assertEqual(record[k], dev[i - 1][k])
            self.assertLessEqual(int(record["covered4"]), int(record["covered5"]))
        gaps = table("full05-gaps")
        self.assertEqual(len(gaps), 3 * len(overlap))
        self.assertEqual(len({(g["display_index"], g["method"]) for g in gaps}), len(gaps))
        for g in gaps:
            x = overlap[int(g["display_index"])]
            k = g["method"]
            self.assertEqual((x["target"], x["hit_" + k], x["word_" + k]), (g["target"], g["hit"], g["word"]))
            if g["margin"]:
                gap = float(g["margin"])
                self.assertAlmostEqual(gap, float(g["read_gap"]) + float(g["lm_gap"]), delta=2e-6)
                self.assertGreaterEqual((2 * int(g["hit"]) - 1) * gap, 0)

    def test_fixed_grid(self):
        grid = {float(r["weight"]): r["minimum"] for r in table("bayes05-sensitivity")}
        self.assertEqual(len(grid), 29)
        weights = table("full05-weights")
        self.assertEqual(len(weights), 4 * len(grid))
        fixed = {(r["dataset"], float(r["weight"])): r for r in weights}
        self.assertEqual(set(fixed), {(ds, w) for ds in COUNTS for w in grid})
        primary = {r["dataset"]: r for r in table("full05-metrics") if r["method"] == "160"}
        for (ds, w), v in fixed.items():
            self.assertEqual(v["dev_minimum"], grid[w])
            self.assertEqual(int(v["n"]), COUNTS[ds])
            self.assertEqual(v["units"], primary[ds]["units"])
            self.assertEqual(int(v["errors"]), sum(int(v[k]) for k in ("sub", "delete", "insert")))
            self.assertAlmostEqual(100 * int(v["errors"]) / int(v["units"]), float(v["rate"]), places=5)
            self.assertLessEqual(int(v["hits"] or 0), int(v["target_count"]))
            if w == 2.5:
                for k in ("errors", "rate", "exact", "sub", "delete", "insert"):
                    self.assertEqual(v[k], primary[ds][k])
        self.assertEqual(
            sum(int(fixed[ds, 2.5]["hits"] or 0) for ds in COUNTS),
            sum(int(v["hit_160"]) for v in table("full05-overlap")),
        )
        cuts = table("full05-cuts063")
        self.assertEqual(len(cuts), 28)
        for r in cuts:
            ds = r["dataset"]
            self.assertIn(
                (r["method"], r["control"]),
                {
                    ("160", "full"),
                    ("half", "full"),
                    ("160", "primary"),
                    ("full", "history"),
                    ("half", "history"),
                    ("full", "retrieval"),
                    ("full", "none"),
                },
            )
            self.assertEqual(int(r["method_errors"]) - int(r["control_errors"]), int(r["difference"]))
            self.assertAlmostEqual(100 * int(r["difference"]) / int(r["units"]), float(r["pp"]), places=5)
            for field in ("control", "method"):
                w = 2.5 if r[field] == "primary" else 0.63
                self.assertEqual(w, float(r[field + "_weight"]))
                if r[field] in ("primary", "160"):
                    self.assertEqual(r[field + "_errors"], fixed[ds, w]["errors"])
                self.assertAlmostEqual(
                    100 * int(r[field + "_errors"]) / int(r["units"]), float(r[field + "_rate"]), places=5
                )

    def test_stages(self):
        rows = table("full05-stages")
        self.assertEqual(len(rows), 25)
        linked = {int(q["display_index"]): q for q in table("full05-overlap")}
        hits = ("original", "direct", "edited", "160")
        calls = {}
        for i, (row, dev) in enumerate(zip(rows, table("bayes05-positions"), strict=True), 1):
            self.assertEqual(int(row["display_index"]), i)
            self.assertEqual(row["number"], dev["number"])
            self.assertEqual(row["target"], dev["target"])
            key = row["number"]
            count = (row["dev_lookups"], row["full_lookups"])
            self.assertEqual(calls.setdefault(key, count), count)
            for a, b in (("original", "base_hit"), ("edited", "flash_hit"), ("160", "hit")):
                self.assertEqual(row["dev_" + a], dev[b])
            for a in hits:
                b = "official" if a == "original" else a
                self.assertEqual(row["full_" + a], linked[i]["hit_" + b] if i in linked else "")
        self.assertEqual(len(calls), 24)
        self.assertEqual([sum(int(x[i] or 0) for x in calls.values()) for i in (0, 1)], [148, 2])
        overlap = [r for r in rows if r["full_160"] != ""]
        self.assertEqual([sum(int(r["dev_" + x]) for r in rows) for x in hits], [5, 16, 25, 25])
        self.assertTrue(all(r["dev_direct"] == r["full_direct"] for r in overlap))
        self.assertEqual([sum(int(r["full_" + x]) for r in overlap) for x in hits], [5, 15, 15, 10])

    def test_crossed_conditions(self):
        summary = table("full05-cross")
        detail = table("full05-cross-positions")
        cells = {r["method"]: r for r in summary}
        self.assertEqual((len(summary), len(cells), len(detail)), (16, 16, 368))
        rows = {(r["method"], int(r["display_index"])): r for r in detail}
        self.assertEqual(len(rows), len(detail))
        labels = {"full": "f", "development": "d"}
        keys = ("fifth_source", "history_source", "retrieval_source")
        for name, cell in cells.items():
            self.assertEqual(name, "".join(labels[cell[field]] for field in keys) + "-" + cell["budget"])
            self.assertIn(cell["budget"], ("all", "160"))
            self.assertEqual((cell["n"], cell["units"], cell["positions"]), ("22", "606", "23"))
            self.assertAlmostEqual(float(cell["rate"]), 100 * int(cell["errors"]) / 606, places=5)
            for a, b in (
                ("hit", "hits"),
                ("history_match", "history_match"),
                ("retrieval_match", "retrieval_match"),
            ):
                self.assertEqual(sum(int(r[a]) for r in detail if r["method"] == name), int(cell[b]))
        current = table("full05-overlap")
        for v in current:
            i = int(v["display_index"])
            for name in cells:
                self.assertEqual(
                    (rows[name, i]["number"], rows[name, i]["target"]), (v["number"], v["target"])
                )
            for method, field in (("fff-160", "160"), ("fff-all", "full")):
                self.assertEqual(
                    (rows[method, i]["hit"], rows[method, i]["word"]), (v["hit_" + field], v["word_" + field])
                )
            self.assertEqual(rows["ddd-160", i]["hit"], "1")
            if v["hit_edited"] == "1" and v["hit_160"] == "0":
                self.assertEqual(rows["ffd-160", i]["hit"], "1")
