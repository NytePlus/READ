"""Offline checks of the model boundary and resumable, strictly paired generation."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from eval.postedit import export_hypotheses, load_candidates, parse, stage_name
from exp.postedit import generate
from model.backends import llm_postedit as llm
from model.backends.web_search import public_query, search_web


def completion(output="hello", *, calls=None, finish="stop"):
    return {
        "model": "deepseek-flash",
        "usage": {"completion_tokens": 4, "prompt_tokens": 8},
        "choices": [
            {
                "finish_reason": "tool_calls" if calls else finish,
                "message": {
                    "content": output,
                    "tool_calls": calls,
                    "reasoning_content": "ignored_reasoning_sentinel",
                },
            }
        ],
    }


def lookup(query="Borealis release", cue="today"):
    return {
        "id": "one",
        "type": "function",
        "function": {"name": "search_web", "arguments": json.dumps({"query": query, "time_cue": cue})},
    }


class EditorTests(unittest.TestCase):
    def test_short_prompt_trials_are_distinct_and_paired(self):
        """The historical one-line control is the sole exception to the 40-character cap."""
        root = Path(__file__).resolve().parents[1] / "exp/table2_fifth"
        prompts = json.loads((root / "short24.json").read_text(encoding="utf-8"))
        self.assertIn(llm.PROMPT, prompts.values())
        self.assertEqual(len(prompts), len(set(prompts.values())))
        self.assertGreater(len(prompts["original"]), 40)
        for key, text in prompts.items():
            with self.subTest(key=key):
                if key != "original":
                    self.assertLessEqual(len(text), 40)
                self.assertRegex(text, r"^[^.!?。！？\n]+[.。]$")
                request = llm.DeepSeekPostEditor(system_prompt=text).request("one line")
                self.assertEqual(
                    request["messages"],
                    [
                        {"role": "system", "content": text},
                        {"role": "user", "content": "one line"},
                    ],
                )
                self.assertNotIn("tools", request)
        with (root / "short24-summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            summary = list(csv.DictReader(stream))
        expected = {(p, m) for p in prompts for m in ("deepseek", "llama")}
        self.assertEqual(len(summary), len(expected))
        self.assertEqual({(r["prompt"], r["model"]) for r in summary}, expected)
        for r in summary:
            self.assertEqual(int(r["chars"]), len(prompts[r["prompt"]]))
            self.assertEqual((r["sentences"], r["words"]), ("24", "643"))
            self.assertEqual((r["four_errors"], r["four_hits"]), ("32", "5"))
            self.assertEqual(int(r["fifth_hits"]), 5 + int(r["gains"]) - int(r["losses"]))

    def test_one_sentence_per_mode_and_separate_archive_cache(self):
        hyp = "a line of speech"
        for mode in ("off", "auto"):
            with self.subTest(mode=mode):
                editor = llm.DeepSeekPostEditor(web=mode)
                system, user = editor.request(hyp)["messages"]
                self.assertLessEqual(len(system["content"]), 40)
                self.assertRegex(system["content"], r"^[^.!?。！？\n]+[.。]$")
                self.assertIn("世界知识", system["content"])
                self.assertEqual("search_web" in system["content"], mode == "auto")
                self.assertEqual(user, {"role": "user", "content": hyp})
        archive = llm.DeepSeekPostEditor(system_prompt="Archived prompt.")
        self.assertEqual(archive.request(hyp)["messages"][0]["content"], "Archived prompt.")
        self.assertNotEqual(archive.fingerprint(hyp), llm.DeepSeekPostEditor().fingerprint(hyp))

    @patch.object(llm, "_post")
    def test_default_single_current_only(self, post):
        post.return_value = completion("a proper name")
        editor = llm.DeepSeekPostEditor()
        result = editor.generate("a propper name")
        post.assert_called_once()
        payload, key_name = post.call_args.args
        self.assertEqual(key_name, llm.KEY_ENV)
        self.assertEqual(
            payload["messages"],
            [{"role": "system", "content": llm.PROMPT}, {"role": "user", "content": "a propper name"}],
        )
        self.assertNotIn("tools", payload)
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual((payload["temperature"], payload["max_tokens"]), (0, 384))
        self.assertNotIn("ignored_reasoning_sentinel", str(result))
        self.assertEqual(result["searches"], 0)

    @patch.object(llm, "search_web")
    @patch.object(llm, "_post")
    def test_model_requests_one_search(self, post, search):
        search.return_value = [{"site": "example.org", "title": "Borealis"}]
        post.side_effect = [completion(None, calls=[lookup()]), completion("today Borealis")]
        result = llm.DeepSeekPostEditor(web="auto").generate("today bore alias")
        search.assert_called_once_with("Borealis release")
        self.assertEqual(
            (result["generated"], result["requests"], result["searches"]), ("today Borealis", 2, 1)
        )
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (16, 8))
        first = post.call_args_list[0].args[0]
        self.assertEqual(len(first["messages"]), 2)
        self.assertIn("tools", first)
        final = post.call_args.args[0]
        self.assertNotIn("tools", final)
        self.assertEqual(final["messages"][-1]["tool_call_id"], "one")
        self.assertNotIn("ignored_reasoning_sentinel", str(final))
        self.assertNotIn("example.org", str(result))

    @patch.object(llm, "search_web")
    @patch.object(llm, "_post")
    def test_stable_fact_uses_no_search(self, post, search):
        post.return_value = completion("Paris")
        self.assertEqual(llm.DeepSeekPostEditor(web="auto").generate("Pair is")["generated"], "Paris")
        self.assertEqual(len(post.call_args.args[0]["tools"]), 1)
        search.assert_not_called()

    @patch.object(llm, "search_web")
    @patch.object(llm, "_post")
    def test_no_implicit_web_or_multiple_searches(self, post, search):
        post.return_value = completion(None, calls=[lookup(), lookup()])
        with self.assertRaises(llm.PostEditError):
            llm.DeepSeekPostEditor().generate("today bore alias")
        editor = llm.DeepSeekPostEditor(web="auto")
        self.assertEqual(editor.generate("today bore alias")["finish"], "search_failed")
        post.return_value = completion(None, calls=[lookup()])
        self.assertEqual(editor.generate("a stable fact")["searches"], 0)
        search.assert_not_called()
        search.side_effect = TimeoutError()
        result = editor.generate("today bore alias")
        self.assertEqual(result["generated"], "today bore alias")
        self.assertEqual((result["finish"], result["failed_searches"]), ("search_failed", 1))

    def test_configs_are_distinct(self):
        plain = llm.DeepSeekPostEditor()
        default = llm.DeepSeekPostEditor(thinking="default")
        self.assertNotIn("thinking", default.request("hello"))
        self.assertNotEqual(plain.fingerprint("hello"), default.fingerprint("hello"))
        self.assertEqual(
            plain.fingerprint("hello"), llm.DeepSeekPostEditor(key_env="OTHER").fingerprint("hello")
        )
        with self.assertRaises(ValueError):
            llm.DeepSeekPostEditor(web="auto", thinking="default")

    @patch("model.backends.llm_postedit.http.client.HTTPSConnection")
    def test_errors_do_not_echo_gateway_body_or_follow_redirects(self, connection):
        editor = llm.DeepSeekPostEditor(key_env="TEST_AISPEECH_KEY")
        with patch.dict("os.environ", {"TEST_AISPEECH_KEY": "dummy-test-only-value"}):
            client = connection.return_value
            client.getresponse.return_value.status = 302
            with self.assertRaisesRegex(llm.PostEditError, "HTTP 302"):
                editor.generate("a line")
            self.assertEqual(client.request.call_count, 1)
            client.getresponse.return_value.read.assert_not_called()
            client.getresponse.return_value.status = 200
            client.getresponse.return_value.read.return_value = b"dummy-test-only-value"
            with self.assertRaisesRegex(llm.PostEditError, "Invalid gateway response"):
                editor.generate("a line")
            client.close.assert_called()

    def test_reject_sensitive_or_unbounded_queries(self):
        for query in (
            "https://example.org",
            "person@example.org",
            "123456789",
            "today the whole line",
            "one two three four five six seven",
        ):
            with self.subTest(query=query), self.assertRaises(ValueError):
                public_query(lookup(query), "today the whole line")

    def test_search_via_ddgs_only_returns_bounded_public_results(self):
        from types import SimpleNamespace
        from model.backends.live_search import search_once

        factory = Mock()
        search = factory.return_value.text
        module = SimpleNamespace(DDGS=factory)
        errors = SimpleNamespace(DDGSException=RuntimeError)
        hit = dict(href="https://www.gutenberg.org/ebooks/112", title="Term", body="x" * 600)
        bad = [
            dict(hit, href=u)
            for u in (
                "file:///tmp/example",
                "https://me@www.gutenberg.org",
                "https://evilgutenberg.org",
                "https://gutenberg.org.example.org",
            )
        ]
        with patch.dict("sys.modules", {"ddgs": module, "ddgs.exceptions": errors}):
            search.return_value = bad + [hit] * 11
            rows = search_web("rare term", archive=True)
            self.assertEqual(len(rows), 5)
            self.assertEqual(len(rows[0]["snippet"]), 360)
            self.assertEqual({r["site"] for r in rows}, {"www.gutenberg.org"})
            factory.assert_called_once_with(timeout=12)
            search.assert_called_once_with(
                "rare term (site:gutenberg.org OR site:wikisource.org)",
                region="us-en",
                backend="yahoo",
                max_results=10,
            )
            search.reset_mock()
            search.side_effect = [[], [hit]]
            self.assertEqual(len(search_web("rare term", source=True, archive=True)), 1)
            self.assertEqual([c.kwargs["backend"] for c in search.call_args_list], ["auto", "yahoo"])
            self.assertEqual(search.call_args_list[0].args, ("rare term site:gutenberg.org",))
            search.side_effect = RuntimeError("private details")
            with self.assertRaisesRegex(OSError, "^DDGS lookup failed$"):
                search_once("rare term")

    def test_abstains_on_bad_output(self):
        cited = dict(finish="stop", generated="中文 [1]", searches=1)
        self.assertEqual(parse("中文", cited, "zh-en"), ("中文", "wrapper"))
        for response, finish, reason in [
            ("bad", "length", "cutoff"),
            ("", "stop", "empty"),
            ("a\nb", "stop", "wrapper"),
            ("English", "stop", "script"),
            ("中文 一 二 三 四 五 六 七 八 九 十", "stop", "overflow"),
            ("中文", "stop", "same"),
            ("x", "content_filter", "content_filter"),
        ]:
            with self.subTest(reason=reason):
                self.assertEqual(
                    parse("中文", dict(generated=response, finish=finish), "zh-en"), ("中文", reason)
                )

    @patch.object(llm, "_post")
    def test_invalid_protocol_raises_sanitized_error(self, post):
        for answer in (
            None,
            {"error": "ignored_reasoning_sentinel"},
            {"choices": []},
            completion("hello", finish="bad"),
        ):
            post.return_value = answer
            with self.assertRaises(llm.PostEditError) as caught:
                llm.DeepSeekPostEditor().generate("a line")
            self.assertNotIn("ignored_reasoning_sentinel", str(caught.exception))


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.input = self.root / "test.jsonl"
        self.editor = llm.DeepSeekPostEditor()

    @patch.object(llm, "_post")
    def test_resume_and_cache_separation(self, post):
        export_hypotheses(self.root, "test", {"1": "hello", "2": "my world", "3": ""})
        post.side_effect = [completion(), llm.PostEditError("unavailable"), completion("my word")]
        with self.assertRaises(llm.PostEditError):
            generate(self.editor, self.input, self.out, "test", "zh-en")
        self.assertFalse((self.out / "test.jsonl").exists())
        counts = generate(self.editor, self.input, self.out, "test", "zh-en")
        self.assertEqual(counts["cached"], 1)
        self.assertEqual(generate(self.editor, self.input, self.out, "test", "zh-en"), {"cached": 3})
        self.assertEqual(post.call_count, 3)
        streams = [{"1": {}, "2": {}, "3": {}} for _ in range(4)]
        rows = load_candidates(self.out, "test", streams)
        self.assertEqual(rows["2"]["texts"], ["my word"])
        self.assertFalse(any("generated" in row for row in rows.values()))
        self.assertEqual(stage_name("segments", None, "test"), "segments")
        self.assertNotEqual(stage_name("segments", self.out, "test"), "segments")
        with self.assertRaises(ValueError):
            generate(llm.DeepSeekPostEditor(web="auto"), self.input, self.out, "test", "zh-en")
        with self.assertRaises(ValueError):
            load_candidates(self.out, "test", [{"wrong": {}}] * 4)
        with self.assertRaises(ValueError):
            export_hypotheses(self.root, "test", {"1": "changed"})

    @patch.object(llm, "_post")
    def test_validate_entire_projection_before_api(self, post):
        for row in ({"id": "b", "hyp": "text", "reference": "gold"}, {"id": "a", "hyp": "duplicate"}):
            self.input.write_text('{"id":"a","hyp":"ok"}\n' + json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                generate(self.editor, self.input, self.out, "test", "en")
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
