"""Offline checks for the chronological transcript boundary and the actual model request."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp.postedit import generate
from exp.postedit_context import contexts
from model.backends import llm_postedit as llm


class ContextTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.path = self.base / "earlier.jsonl"
        self.src = self.base / "queries.jsonl"
        self.out = self.base / "out"
        self.hyps = {"1-8-0002": "metal grate", "1-8-0007": "green leaf", "1-9-0000": "first line"}
        self.src.write_text("".join(json.dumps(dict(id=u, hyp=h)) + "\n" for u, h in self.hyps.items()))

    def prior(self, *rows):
        self.path.write_text("".join(json.dumps(dict(id=u, text=s)) + "\n" for u, s in rows))

    def test_prior_is_disjoint_and_strictly_before_each_utterance(self):
        self.prior(("1-8-0005", "new line"), ("1-8-0001", "first line"), ("1-8-0003", "middle line"))
        out = contexts("LS-clean", self.hyps, self.path, "full")
        self.assertEqual(out["1-8-0002"], (["1-8-0001"], "first line"))
        self.assertEqual(out["1-8-0007"][1], "first line\nmiddle line\nnew line")
        self.assertEqual(out["1-9-0000"], ([], ""))
        self.assertEqual(contexts("LS-clean", self.hyps, self.path, "none")["1-8-0002"], ([], ""))

    def test_numeric_call_order_and_retrieval_use_only_past_text(self):
        self.prior(*[(f"abc-{i}", "cobalt" if i == 1 else f"row {i}") for i in reversed(range(12))])
        pick = lambda window: contexts("SPGI-val", {"abc-12": "cobalt sky"}, self.path, window)["abc-12"][0]
        self.assertEqual(pick("prev5"), [f"abc-{i}" for i in range(7, 12)])
        self.assertEqual(pick("prev20"), [f"abc-{i}" for i in range(12)])
        self.assertEqual(pick("related"), ["abc-1", "abc-8", "abc-9", "abc-10", "abc-11"])

    @patch.object(llm, "_post")
    def test_selected_default_caps_history_but_leaves_empty_history_unchanged(self, post):
        self.src.write_text('{"id":"a-30","hyp":"my sentence"}\n{"id":"b-0","hyp":"start"}\n')
        self.prior(*[(f"a-{i}", f"row {i}") for i in reversed(range(30))])
        post.return_value = {
            "model": "deepseek-flash",
            "usage": {"completion_tokens": 4, "prompt_tokens": 10},
            "choices": [{"finish_reason": "stop", "message": {"content": "plain text"}}],
        }
        editor = llm.DeepSeekPostEditor()
        generate(editor, self.src, self.out, "SPGI-val", "en", prior=self.path)
        expected = editor.request("my sentence")
        history = "\n".join(f"row {i}" for i in range(10, 30))
        expected["messages"].insert(1, {"role": "assistant", "content": history})
        self.assertEqual(post.call_args_list[0].args[0], expected)
        self.assertEqual(post.call_args_list[1].args[0], editor.request("start"))
        cached = generate(editor, self.src, self.out, "SPGI-val", "en", prior=self.path, window="prev20")
        self.assertEqual(cached, {"cached": 2})
        with self.assertRaisesRegex(ValueError, "Stale"):
            generate(editor, self.src, self.out, "SPGI-val", "en", prior=self.path, window="full")
        self.assertEqual(post.call_count, 2)

    @patch.object(llm, "_post")
    def test_window_requires_separate_prior_projection(self, post):
        editor = llm.DeepSeekPostEditor()
        with self.assertRaisesRegex(ValueError, "requires"):
            generate(editor, self.src, self.out, "LS-clean", "en", window="prev20")
        for suffix in ("partial", "jsonl"):
            self.path = self.base / ("LS-clean." + suffix)
            self.prior(("1-8-0001", "earlier"))
            with self.assertRaisesRegex(ValueError, "separate"):
                generate(editor, self.src, self.base, "LS-clean", "en", prior=self.path)
        post.assert_not_called()

    @patch.object(llm, "_post")
    def test_invalid_projection_never_reaches_gateway(self, post):
        for item in [
            dict(id="1-8-0002", text="evaluated"),
            dict(id="1-8-2", text="aliased ID"),
            dict(id="1-8-0009", text="later"),
            dict(id="2-8-0001", text="another recording"),
            dict(id="1-8-0000", text="duplicate"),
            dict(id="1-8-0001", text="prior", reference="forbidden"),
            dict(id="1-8-0001", text="prior", targets=["forbidden"]),
            dict(id="1-8-0001", text="one\ntwo"),
        ]:
            self.path.write_text('{"id":"1-8-0000","text":"valid"}\n' + json.dumps(item) + "\n")
            with self.subTest(row=item), self.assertRaises(ValueError):
                generate(llm.DeepSeekPostEditor(), self.src, self.out, "LS-other", "en", prior=self.path)
        post.assert_not_called()

    @patch.object(llm, "_post")
    def test_only_history_changes_and_cache_checks_it(self, post):
        self.prior(("1-8-0001", "earlier words"), ("1-8-0005", "next words"))
        post.return_value = {
            "model": "deepseek-flash",
            "usage": {"completion_tokens": 4, "prompt_tokens": 10},
            "choices": [{"finish_reason": "stop", "message": {"content": "plain text"}}],
        }
        editor = llm.DeepSeekPostEditor()

        def run():
            return generate(editor, self.src, self.out, "LS-clean", "en", prior=self.path)

        run()
        self.assertEqual(post.call_count, 3)
        for call, hyp, prior in zip(
            post.call_args_list,
            self.hyps.values(),
            ("earlier words", "earlier words\nnext words", ""),
            strict=True,
        ):
            baseline = editor.request(hyp)
            if prior:
                baseline["messages"].insert(1, {"role": "assistant", "content": prior})
            self.assertEqual(call.args[0], baseline)
        self.assertEqual(run(), {"cached": 3})
        self.prior(("1-8-0001", "different"))
        with self.assertRaises(ValueError):
            run()
        self.assertEqual(post.call_count, 3)
        self.assertNotIn("earlier words", (self.out / "LS-clean.jsonl").read_text())
