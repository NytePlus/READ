"""Recompute the published denominators and paired retrieval checks without private inputs."""

import csv
from pathlib import Path
from unittest import TestCase


def rows(name):
    path = Path(__file__).resolve().parents[1] / "exp/table2_fifth" / ("devfull-" + name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class PublishedRetrieval(TestCase):
    def test_probe_threshold_and_balanced_worker_comparison(self):
        engines = rows("engines")
        ddgs = [r for r in engines if r["provider"].startswith("DDGS")]
        self.assertEqual(len(ddgs), 5)
        self.assertEqual(sum(int(r["ordinary_ok"]) == 3 for r in ddgs), 2)
        self.assertEqual(sum(int(r["site_gutenberg"]) for r in ddgs), 0)
        for e in engines:
            self.assertEqual(
                sum(int(e[k]) > 0 for k in ("eclipse", "shakespeare", "austen")), int(e["ordinary_ok"])
            )
        blocks = rows("workers")
        self.assertEqual([int(x["workers"]) for x in blocks], [6, 16, 16, 6, 16, 6, 6, 16])
        for r in blocks:
            self.assertEqual(int(r["peak"]), int(r["workers"]))
            self.assertEqual(sum(int(r[k]) for k in ("nonempty", "empty", "failed")), int(r["searches"]))
        for n, elapsed, nonempty in ((6, 43.004, 200), (16, 33.222, 199)):
            part = [r for r in blocks if int(r["workers"]) == n]
            self.assertAlmostEqual(sum(float(r["seconds"]) for r in part), elapsed)
            self.assertEqual(sum(int(r["searches"]) for r in part), 256)
            self.assertEqual(sum(int(r["nonempty"]) for r in part), nonempty)

    def test_matched_queries(self):
        data = rows("matched-queries")
        total = next(r for r in data if r["scope"] == "all")
        for k in total.keys() - {"scope"}:
            self.assertEqual(int(total[k]), sum(int(r[k]) for r in data if r["scope"] != "all"))
        self.assertEqual(int(total["paired"]), 87)
        self.assertEqual(int(total["dev_gutenberg"]), 33)
        self.assertEqual(int(total["new_gutenberg"]), 0)

    def test_cross_predictions_and_margins(self):
        positions = rows("positions")
        crossings = rows("cross")
        self.assertEqual(len(crossings), 25)
        self.assertEqual(len({(r["number"], r["position"]) for r in crossings}), 25)
        self.assertEqual(len({r["number"] for r in crossings}), 24)
        self.assertEqual(sum(int(r["coverage"]) for r in positions), 23)
        for p, r in zip(positions, crossings, strict=True):
            for k in ("number", "position", "target"):
                self.assertEqual(p[k], r[k])
            for key, experiment in (("dev", "dev_dev"), ("bayes", "new_new"), ("history_only", "new_gt")):
                self.assertEqual(p[key], r[experiment])
                self.assertEqual(p[key + "_hit"], r[experiment + "_hit"])
            if r["new_new_hit"] == "0":
                self.assertEqual(p["coverage"] == "1", bool(r["cost_delta"]))
            if r["cost_delta"]:
                self.assertGreaterEqual(float(r["cost_delta"]), 0)
                self.assertAlmostEqual(
                    float(r["cost_delta"]), float(r["read_delta"]) + float(r["lm_delta"]), places=4
                )
        preserved = [r for r in crossings if r["dev_delta_same_pair"]]
        self.assertEqual([r["number"] for r in preserved], ["3", "20"])
        for r in preserved:
            self.assertEqual(r["same_paths_and_read"], "1")
            self.assertLess(float(r["dev_delta_same_pair"]), 0)
            self.assertGreater(float(r["cost_delta"]), 0)
        cells = rows("cross-totals")
        self.assertEqual(len(cells), 6)
        for cell in cells:
            k = cell["condition"] + "_hit"
            self.assertEqual(sum(int(r[k]) for r in crossings), int(cell["hits"]))
            self.assertEqual(int(cell["units"]), 643)
            self.assertAlmostEqual(float(cell["wer"]), 100 * int(cell["errors"]) / 643, delta=0.000051)
        self.assertEqual(
            {r["condition"]: int(r["hits"]) for r in cells},
            dict(dev_dev=25, dev_new=17, dev_gt=7, new_dev=21, new_new=16, new_gt=7),
        )

    def test_full_sweep(self):
        metrics = rows("metrics")
        for ds, size in (("LS-clean", 2620), ("ASRU-test", 16152)):
            subset = {r["method"]: r for r in metrics if r["dataset"] == ds}
            self.assertEqual(set(subset), {"official", "four", "draft", "flash", "bayes", "prior_sweep"})
            self.assertEqual(len({r["units"] for r in subset.values()}), 1)
            for r in subset.values():
                self.assertEqual(int(r["utterances"]), size)
                self.assertEqual(sum(int(r[k]) for k in "SDI"), int(r["errors"]))
                self.assertAlmostEqual(
                    float(r["rate"]), 100 * int(r["errors"]) / int(r["units"]), delta=0.00000051
                )
            contrasts = [r for r in rows("paired") if r["dataset"] == ds]
            self.assertEqual(len(contrasts), 6)
            for pair in contrasts:
                x, y = subset[pair["method"]], subset[pair["control"]]
                delta = int(x["errors"]) - int(y["errors"])
                self.assertEqual(int(pair["difference"]), delta)
                self.assertAlmostEqual(float(pair["pp"]), 100 * delta / int(x["units"]), delta=0.0000051)
                self.assertLessEqual(int(pair["improved"]) + int(pair["worse"]), size)
        held = rows("clean-positions")
        self.assertEqual(len(held), 12)
        self.assertEqual({int(r["number"]) for r in held if r["same_history"] == "0"}, {4, 6, 9, 12})
        for r in held:
            self.assertLessEqual(int(r["covered4"]), int(r["covered5"]))
            self.assertLessEqual(int(r["history_size"]), 20)

    def test_context_partitions(self):
        pieces = rows("context")
        self.assertEqual(len(pieces), 2 * len(rows("metrics")))
        stages = {r["dataset"]: r for r in rows("stages")}
        for run in rows("metrics"):
            pair = [r for r in pieces if r["dataset"] == run["dataset"] and r["method"] == run["method"]]
            self.assertEqual(sorted(r["has_passage"] for r in pair), ["0", "1"])
            with_text = next(r for r in pair if r["has_passage"] == "1")
            self.assertEqual(with_text["utterances"], stages[run["dataset"]]["retained_prior"])
            for name in ("utterances", "units", "errors", "S", "D", "I"):
                self.assertEqual(sum(int(r[name]) for r in pair), int(run[name]))
            for r in pair:
                self.assertEqual(sum(int(r[k]) for k in "SDI"), int(r["errors"]))
                self.assertAlmostEqual(
                    float(r["rate"]), 100 * int(r["errors"]) / int(r["units"]), delta=0.00000051
                )
        keys = ["covered4", "covered5", "hit_official", "hit_draft", "hit_flash", "hit_four", "hit_bayes"]
        self.assertEqual(
            [sum(int(r[k]) for r in rows("clean-positions")) for k in keys], [11, 12, 3, 9, 10, 7, 8]
        )


def exported(name):
    path = Path(__file__).resolve().parents[1] / "exp/table2_fifth" / (name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class DDGSControl(TestCase):
    def test_same_drafts_and_scoring(self):
        positions = exported("ddgs25-positions")
        comparison = exported("ddgs25-compare")
        crossings = exported("ddgs25-cross")
        self.assertEqual(len(crossings), 25)
        change = {-1: [], 0: [], 1: []}
        for p, s, c, x in zip(positions, rows("positions"), comparison, crossings, strict=True):
            for key in ("number", "position", "target"):
                self.assertEqual({q[key] for q in (p, s, c, x)}, {p[key]})
            for key in ("four", "draft", "draft_bayes"):
                self.assertEqual(p[key], s[key])
            self.assertEqual(p["bayes"], x["new_new"])
            self.assertEqual(s["bayes"], x["sx_sx"])
            self.assertEqual(c["ddgs_bayes"], p["bayes"])
            self.assertEqual(c["sx_bayes"], s["bayes"])
            change[int(c["delta"])].append(int(p["number"]))
            if x["new_new_hit"] == "0":
                self.assertEqual(bool(x["cost_delta"]), p["coverage"] == "1")
            if x["cost_delta"]:
                self.assertGreaterEqual(float(x["cost_delta"]), 0)
                self.assertAlmostEqual(
                    float(x["read_delta"]) + float(x["lm_delta"]), float(x["cost_delta"]), places=4
                )
        self.assertEqual(change[1], [1, 3, 4, 10, 14, 20])
        self.assertEqual(change[-1], [12, 13])
        self.assertEqual([int(p["number"]) for p in positions if p["coverage"] == "0"], [15, 16])
        cells = exported("ddgs25-cross-totals")
        self.assertEqual(len(cells), 12)
        for cell in cells:
            n = sum(int(r[cell["condition"] + "_hit"]) for r in crossings)
            self.assertEqual(int(cell["hits"]), n)
            self.assertEqual(int(cell["units"]), 643)
            self.assertAlmostEqual(float(cell["wer"]), 100 * int(cell["errors"]) / 643, delta=0.000051)
        self.assertEqual(
            {r["condition"]: int(r["hits"]) for r in cells},
            dict(
                dev_dev=25,
                dev_new=21,
                dev_sx=17,
                dev_gt=7,
                new_dev=22,
                new_new=20,
                new_sx=16,
                new_gt=7,
                sx_dev=21,
                sx_new=19,
                sx_sx=16,
                sx_gt=7,
            ),
        )

    def test_current_engines(self):
        pairs = exported("ddgs25-queries")
        x = next(p for p in pairs if p["comparison"] == "searxng_vs_ddgs" and p["stage"] == "base")
        self.assertEqual(
            [
                int(x[k])
                for k in (
                    "left",
                    "right",
                    "shared",
                    "left_ok",
                    "right_ok",
                    "left_gutenberg",
                    "right_gutenberg",
                )
            ],
            [117, 117, 117, 86, 111, 0, 47],
        )
        for r in pairs:
            if r["comparison"] == "ddgs_vs_oldplan":
                for k in ("ok", "gutenberg"):
                    self.assertEqual(r["left_" + k], r["right_" + k])
        for label in ("ddgs25", "oldplan25"):
            summary = exported(label + "-search")
            self.assertEqual({r["stage"] for r in summary}, {"all", "base", "ed"})
            for r in summary:
                self.assertEqual(
                    int(r["requests"]), sum(int(r[k]) for k in ("nonempty", "empty", "failures"))
                )
                self.assertEqual((r["fallback"], r["partial_empty"]), ("", ""))
        for r in exported("ddgs25-stages"):
            self.assertEqual((int(r["units"]), int(r["total"]), int(r["n"])), (643, 25, 24))
            self.assertAlmostEqual(float(r["wer"]), 100 * int(r["errors"]) / 643, delta=0.000051)
            if r["run"] != "archive":
                label = {"searxng": "devfull", "ddgs": "ddgs25", "oldplan": "oldplan25"}[r["run"]]
                records = exported(label + "-positions")
                self.assertEqual(int(r["hits"]), sum(int(p[r["stage"] + "_hit"]) for p in records))

    def test_old_plan_and_fresh_retrieval(self):
        rows_old = exported("oldplan25-positions")
        crossing = exported("oldplan25-cross")
        self.assertEqual(len(rows_old), 25)
        self.assertEqual(sum(int(r["flash_hit"]) for r in rows_old), 25)
        self.assertEqual([int(r["number"]) for r in rows_old if r["bayes_hit"] == "0"], [2, 12])
        for r in crossing:
            self.assertEqual(r["new_dev_hit"], "1")
            if r["new_new_hit"] == "0":
                self.assertEqual(r["same_paths_and_read"], "1")
                self.assertLess(float(r["dev_delta_same_pair"]), 0)
                self.assertGreater(float(r["cost_delta"]), 0)
        calls = next(v for v in exported("oldplan25-matched-queries") if v["scope"] == "all")
        self.assertEqual(
            [int(calls[k]) for k in ("paired", "same_ordered_urls", "identical_hits")], [144, 45, 40]
        )

    def test_history_controls(self):
        for label in ("ddgs25", "oldplan25"):
            detail = exported(label + "-history")
            self.assertEqual(len(detail), 200)
            for row in detail:
                self.assertLessEqual(int(row["history"]) + int(row["evidence"]), 160)
            for c in exported(label + "-history-totals"):
                group = [d for d in detail if d["condition"] == c["condition"]]
                self.assertEqual(len(group), 25)
                self.assertEqual(sum(int(d["hit"]) for d in group), int(c["hits"]))
            key = lambda d: (d["number"], d["position"])
            for tag in ("short", "equal", "long"):
                a, b = [
                    {key(d): d for d in detail if d["condition"] == tag + "_" + k}
                    for k in ("archive", "live")
                ]
                self.assertEqual(a.keys(), b.keys())
                for i in a:
                    self.assertEqual(a[i]["history"], b[i]["history"])
                    if tag != "short":
                        self.assertEqual(a[i]["evidence"], b[i]["evidence"])

    def test_exact_vs_possessive_evidence(self):
        examples = exported("ddgs25-evidence")
        self.assertEqual(len(examples), 25)
        for key, count in (
            ("archive", (17, 23)),
            ("searxng", (5, 10)),
            ("ddgs", (15, 18)),
            ("oldplan", (15, 19)),
        ):
            cols = key + "_standalone", key + "_including_possessives"
            self.assertEqual(tuple(sum(int(x[k]) for x in examples) for k in cols), count)
            for x in examples:
                self.assertLessEqual(int(x[cols[0]]), int(x[cols[1]]))
