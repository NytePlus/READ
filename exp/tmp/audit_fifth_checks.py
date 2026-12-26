# 实验目的：用可穷举的小例子验证五路复选、无参考纠错输入、词项对齐及统计口径。
# CPU checks                | Run | Passed | Failed
# Prompt to release metrics |  17 |     17 |      0
"""CPU checks in the Table 2 environment. No ASR, reference or model files required."""

import unittest
from itertools import permutations, product
from unittest.mock import patch

import audit_fifth_generate as gen
import editdistance
from audit_fifth_base import costs, lengths, pick, wer
from audit_fifth_parse import parse
from audit_fifth_report import (
    CONTRASTS,
    branch,
    intervals,
    occurrence,
    read_path,
    seg_oracle,
    target_hits,
    trace,
)


class FifthChecks(unittest.TestCase):
    def test_input_boundary(self):
        q = dict(id="test-id", current="Horrence", history="earlier sentence")
        hashes = set()
        for mode in ("A", "B", "C"):
            with patch.object(gen, "FORMAT", mode):
                messages = gen.messages(q)
                self.assertEqual([m["role"] for m in messages], ["system", "user"])
                self.assertNotIn("test-id", str(messages))
                self.assertNotIn("Horace", str(messages))
                self.assertEqual(q["history"] in str(messages), mode != "C")
                if mode != "A":
                    self.assertEqual(messages[1]["content"], q["current"])
                self.assertEqual(gen.hash_prompt(q), gen.hash_prompt(dict(q, id="ignored")))
                with self.assertRaises(AssertionError):
                    gen.messages(dict(q, ref="leak"))
                hashes.add(gen.hash_prompt(q))
        self.assertEqual(len(hashes), 3)

    def test_filter(self):
        def check(h, raw, expected, reason, finish="stop", lang="en"):
            self.assertEqual(parse(h, dict(generated=raw, finish=finish), lang), (expected, reason))

        check("abc", "", "abc", "empty")
        check("abc", "abc.", "abc", "same")
        check("hello", "hi", "hi", "edit")
        check("hi", "Corrected transcript: hello", "hello", "edit")
        check("hi", "history\nCURRENT\nhello", "hello", "edit")
        check("abc", "abc\ndef", "abc", "wrapper")
        check("hi", "this is a long explanation of my work", "hi", "overflow")
        check("hi", "hey", "hi", "cutoff", "length")
        check("说hello", "say hello", "说hello", "script", lang="zh-en")

    def test_cap_and_permutation(self):
        texts = ["hi", "hi there", "hi there friend", "hi there good friend"]
        self.assertEqual(lengths("stay " * 8, "en"), (8, 6))
        self.assertEqual(lengths("hello there " * 5, "en"), (10, 6))
        v = costs(texts, [0.0] * 4, [0.0] * 4, "en")
        for t, n in zip(v, [1, 2, 2.5, 2.5], strict=True):
            self.assertAlmostEqual(t, -0.63 * 4.5 * n)
        five = texts + [texts[0]]
        vf = costs(five, [0.0] * 5, [0.0] * 5, "en", freeze_cap=True)
        self.assertEqual(vf[:4], v)
        self.assertNotEqual(costs(five, [0.0] * 5, [0.0] * 5, "en")[:4], v)
        for order in permutations(range(5)):
            ts = [five[i] for i in order]
            s = dict(texts=ts, reads=[0.0] * 5)
            self.assertEqual(ts[pick(s, [0.0] * 5, "en")], "hi there")
        guarded = costs(texts + ["stay " * 8], [0.0] * 5, [0.0] * 5, "en")
        self.assertGreater(guarded[-1], 0.0)

    def test_wer_trace(self):
        words = [w for n in range(5) for w in product(("a", "b"), repeat=n)]
        for ref, hyp in product(words, repeat=2):
            (s, d, i), where = trace(ref, hyp)
            self.assertEqual(sum((s, d, i)), editdistance.eval(ref, hyp))
            self.assertEqual(len(ref) - d + i, len(hyp))
            kept = [j for j in where if j is not None]
            self.assertEqual(kept, sorted(set(kept)))

    def test_exact_occurrences(self):
        f = wer("the Abbé Conti and Horace and Horace", "en")
        n = wer("Abbé Conti", "en")
        self.assertEqual(n, ("abbe", "conti"))
        self.assertEqual(occurrence(f, 1, n, f)[0], 1)
        self.assertEqual(occurrence(f, 1, n, wer("the abbey conti and Horace and Horace"))[0], 0)
        self.assertEqual(occurrence(f, 1, n, wer("the abbe mr conti and Horace and Horace"))[0], 0)
        self.assertEqual(occurrence(f, 1, n, ())[0], 0)
        hyp = wer("the abbe conti and horrence and horace")
        words = {k: hyp for k in ("large-v3", "medium", "nemo", "omni", "fifth")}
        hits = list(target_hits("LS-clean", "id", f, words))
        self.assertEqual(sorted((t["index"], t["hits"]["fifth"]) for t in hits), [(1, 1), (4, 0), (6, 1)])

    def test_oracle(self):
        for lang, texts in (
            ("en", [["we go", "", "hello"], ["there", "go now"], ["now", ""]]),
            ("zh-en", [["你好", "hi"], ["world", "中文"], ["啊", ""]]),
        ):
            choices = [list(wer(t, lang) for t in col) for col in texts]
            opts = [sum(parts, ()) for parts in product(*choices)]
            for ref in [*opts, (), ("a", "hi")]:
                expected = min(editdistance.eval(ref, candidate) for candidate in opts)
                self.assertEqual(seg_oracle(ref, [{"texts": col} for col in texts], lang), expected)

    def test_duplicate_is_not_a_vote(self):
        s = dict(
            texts=["red", "red", "red", "blue", "red"], reads=[1.0, 1.0, 1.0, 0.2, 1.0], losses=[1.0] * 5
        )
        self.assertEqual(branch([s], 5, "en"), ("blue", "blue", 0, 0))
        s["texts"][-1] = "green"
        s["reads"][-1] = 0.1
        self.assertEqual(branch([s], 5, "en"), ("green", "green", 1, 1))

    def test_read_bias_and_rendering(self):
        x = dict(texts=["哈", "哈", "哈", "你", "嗨"], reads=[11.0, 10.0, 13.0, 10.3, 10.1])
        y = dict(texts=["好"] * 5, reads=[10.0] * 5)
        self.assertEqual(read_path([x, y], 3), "你好")
        x["reads"][4] = 9.0
        self.assertEqual(read_path([x, y], 3), "嗨好")

    def test_word_counts(self):
        from audit_fifth_targets import METHODS, lexical_counts

        case = {k: 0 for k in (*METHODS, "large-v3", "medium", "omni", "nemo")}
        offered = dict(case, edited=1, omni=1)
        items = [dict(hits=offered, any4=1), dict(hits=dict(case, edited=1, fifth=1), any4=0)]
        counts = lexical_counts(items)
        self.assertEqual([counts[k] for k in ("n", "post_gains", "post_new", "post_kept")], [2, 2, 1, 1])

    def test_empty_current(self):
        # Restore the blank at scoring time even if generation fabricates a sentence.
        raw = {"generated": "这段话是编造的", "finish": "stop"}
        self.assertEqual(parse("", raw, "zh-en"), ("", "empty"))

    def test_single_segment_margin(self):
        from audit_fifth_targets import flip_gap

        part = dict(
            texts=["red", "blue", "green", "red", "red"],
            reads=[0.0, 3.0, 7.0, 1.0, 0.0],
            losses=[2.0, 1.0, 0.0, 2.0, 2.0],
        )
        item = dict(dataset="example", id="i", index=0, target="blue", hits={"fifth": 0})
        gap = flip_gap([part], "fifth", "en", ("blue",), item)
        self.assertEqual(gap[5:10], [0, 1, 0, "large-v3", "medium"])
        self.assertAlmostEqual(gap[-1], 3.0 - 0.63)
        self.assertAlmostEqual(sum(gap[-4:-1]), gap[-1])
        # If no single switch can supply the phrase, report an empty margin.
        item["target"] = "blue whale"
        gap = flip_gap([part], "fifth", "en", ("blue", "whale"), item)
        self.assertEqual(gap[6], 0)
        self.assertEqual(gap[-1], "")
        item.update(target="red", hits={"fifth": 1})
        gap = flip_gap([part], "fifth", "en", ("red",), item)
        self.assertEqual(gap[5:7], [1, 2])
        self.assertEqual(gap[9], "medium")

    def test_meeting_order(self):
        from audit_fifth_base import ALI, by_recording, language

        self.assertEqual(language(ALI), "zh-en")
        timing = {"a": ("room", 4, 6, "0"), "b": ("room", 1, 3, "0"), "c": ("room", 1, 2, "0")}
        with patch("audit_fifth_ali.meetings", return_value=timing):
            groups = list(by_recording(ALI, timing))
        self.assertEqual(groups, [("room", [(1, 2, "c"), (1, 3, "b"), (4, 6, "a")])])

    def test_existing_and_novel_paths(self):
        from audit_fifth_effects import projection, stages

        repeated = dict(
            texts=["red", "blue", "green", "blue", "blue"], reads=[1.0, 3.0, 4.0, 3.0, 0.8], losses=[1.0] * 5
        )
        alt = dict(repeated, texts=[*repeated["texts"][:4], "purple"])
        self.assertEqual(stages([repeated], "en"), [("red",), ("red",), ("blue",), ("blue",)])
        self.assertEqual(stages([alt], "en"), [("red",), ("red",), ("red",), ("purple",)])
        null = projection({"fifth": None, "placebo": [repeated]}, "en")
        self.assertEqual(null["placebo"], null["fifth"])

    def test_normalized_length(self):
        self.assertEqual(lengths("one two three", "en"), (1, 0))

    def test_cap_only_change(self):
        from audit_fifth_effects import stages

        part = dict(
            texts=["red", "red blue green", "red", "red blue green", "red blue green"],
            reads=[0.0, 4.0, 8.0, 9.0, 10.0],
            losses=[1.0] * 5,
        )
        self.assertEqual(stages([part], "en"), [("red",)] + [("red", "blue", "green")] * 3)

    def test_paired_bootstrap(self):
        import tempfile
        from pathlib import Path

        from audit_fifth_base import line
        from audit_fifth_compare import paired_counts

        def fixture(uid, error):
            return line(dict(id=uid, group="x", units=50, errors=dict(four=3, placebo=2, fifth=error)))

        with tempfile.TemporaryDirectory() as root:
            c, a = Path(root) / "c", Path(root) / "a"
            c.write_text(fixture("1", 1) + fixture("2", 1))
            a.write_text(fixture("2", 3) + fixture("1", 2))
            groups = paired_counts(c, a)
            self.assertEqual(intervals([groups], (("A", "C"),)), {"A-C": [-3.0, -3.0]})
            a.write_text(fixture("1", 1))
            with self.assertRaises(AssertionError):
                paired_counts(c, a)

    def test_bootstrap(self):
        points = {method: 0 for contrast in CONTRASTS for method in contrast}
        points.update(units=100, four=5, fifth=4)
        ci = intervals([{"g": points}])
        self.assertEqual(ci["four-fifth"], [-1.0, -1.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
