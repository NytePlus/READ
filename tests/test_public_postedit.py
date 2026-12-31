"""Reference-free fixtures for the optional public post-edit and scoring policies."""

import json
import math
import unittest
from unittest.mock import patch

from eval.lexical import adjusted_costs, changed_spellings
from exp.postedit import candidate
from model.backends import llm_postedit as api
from model.backends.public_postedit import PublicPostEditor
from model.backends.spelling import apply_edits, authorized_edits, evidence, grams, link_sources, phrase_query
from model.backends.web_search import verification_args


def answer(text="", call=None):
    msg = {"role": "assistant", "content": text, "reasoning_content": "never-forward"}
    if call:
        msg["tool_calls"] = [call]
    return {
        "model": "deepseek-flash",
        "choices": [{"message": msg, "finish_reason": "tool_calls" if call else "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 8},
    }


HYP = "A visitor from Wester returned through the garden."
DOC = {"site": "archive.example", "title": "Wyster at the garden", "snippet": "A different visitor."}


def lookup(query="Wester visitor garden", cue="Wester"):
    args = dict(query=query, cue=cue, kind="name")
    return {
        "id": "call_one",
        "type": "function",
        "function": {"name": "search_web", "arguments": json.dumps(args)},
    }


class TestSource(unittest.TestCase):
    def test_policy_boundary(self):
        self.assertNotIn("tools", api.DeepSeekPostEditor().request(HYP))
        for policy in ("auto", "check", "verify"):
            with self.assertRaises(ValueError):
                api.DeepSeekPostEditor(web=policy, thinking="default")
        self.assertLessEqual(max(map(len, (api.EDIT_PROMPT, api.WORD_PROMPT, api.CHECK_PROMPT))), 40)
        for query in (
            "bad",
            "https://example.com",
            "api_key token",
            "0000000 name",
            "one sk-xyz",
            HYP,
            "abc\ndef",
        ):
            with self.assertRaises(ValueError):
                verification_args(lookup(query), HYP)
        with self.assertRaises(ValueError):
            verification_args(lookup(cue="absent"), HYP)
        self.assertLessEqual(len(phrase_query(HYP, HYP).split()), 4)
        self.assertEqual(phrase_query("please wait", "please wait"), "")

    def test_filter_and_authorization(self):
        docs = evidence(
            HYP, HYP, "", [dict(DOC, site="huggingface.co"), dict(DOC, snippet=HYP), dict(DOC, title=HYP)]
        )
        self.assertEqual(len(docs), 1)
        self.assertFalse(grams(docs[0]["snippet"]) & grams(HYP))
        links = link_sources(HYP, HYP, docs)
        self.assertEqual(set(links), {"wester"})
        self.assertEqual(authorized_edits(HYP, HYP, links, {"Wester": "Wyster"}), {"wester": "Wyster"})
        for mapping in (None, [], {"Wester": "Westerly"}, {"Wester": "a sentence"}, {"other": "Wyster"}):
            self.assertFalse(authorized_edits(HYP, HYP, links, mapping))
        self.assertEqual(apply_edits("Wester's coat", "Wester's coat", {"wester": "Wyster"}), "Wyster's coat")

    @patch.object(api, "_post")
    def test_end_to_end(self, post):
        post.side_effect = [answer(HYP), answer(call=lookup()), answer("Wyster")]
        queries = []

        def search(query, scope):
            self.assertNotIn("never-forward", query)
            self.assertNotIn(HYP, query)
            queries.append((query, scope))
            return [DOC]

        editor = PublicPostEditor(history="Earlier conversation", lookup=search, provider_id="fixture-v1")
        result = editor.generate(HYP)
        self.assertEqual(result["verified_count"], 1)
        self.assertEqual(result["generated"], HYP.replace("Wester", "Wyster"))
        self.assertEqual(result["requests"], 3)
        self.assertEqual(result["searches"], len(queries))
        final = post.call_args.args[0]
        self.assertNotIn("tools", final)
        self.assertNotIn("tool_choice", final)
        self.assertEqual(final["messages"][-1]["role"], "tool")
        self.assertNotIn("never-forward", str(final))
        row = candidate(editor, "sample", "uid", HYP, "en", result)
        self.assertEqual(row["changed_spellings"], ["wyster"])
        self.assertNotIn("archive.example", str(row))
        self.assertNotIn("query", str(row))
        self.assertNotEqual(editor.fingerprint(HYP), PublicPostEditor().fingerprint(HYP))

    @patch.object(api, "_post")
    def test_outage_preserves_draft(self, post):
        def outage(*_):
            raise TimeoutError

        post.side_effect = [answer(HYP), answer(call=lookup())]
        r = PublicPostEditor(lookup=outage, provider_id="fixture").generate(HYP)
        self.assertEqual(r["generated"], HYP)
        self.assertEqual(r["failed_searches"], 3)
        self.assertEqual(r["requests"], 2)

    @patch.object(api, "_post")
    def test_no_replay_of_unrelated_call(self, post):
        post.return_value = answer(call=lookup())
        editor = api.DeepSeekPostEditor(web="check")
        plan = editor.plan(HYP)
        with self.assertRaises(ValueError):
            editor.resolve("Different input", plan, [DOC])
        self.assertEqual(post.call_count, 1)

    @patch.object(api, "_post")
    def test_public_search_revalidates_cached_request_before_network(self, post):
        post.return_value = answer(call=lookup())
        plan = api.DeepSeekPostEditor(web="check").plan(HYP)

        def no_network(*_):
            self.fail("A rejected query must never reach a search provider")

        editor = PublicPostEditor(lookup=no_network, provider_id="fixture")
        with self.assertRaises(ValueError):
            editor.retrieve("Different utterance", HYP, plan)
        plan["lookup"]["query"] = HYP
        with self.assertRaises(ValueError):
            editor.retrieve(HYP, HYP, plan)

    @patch.object(api, "_post")
    def test_invalid_tool_call_reverts_to_public_phrases_only(self, post):
        post.side_effect = [answer(HYP), answer(call=lookup(cue="absent")), answer("Wyster")]
        calls = []

        def search(query, scope):
            calls.append((query, scope))
            return [DOC]

        editor = PublicPostEditor(lookup=search, provider_id="fixture")
        r = editor.generate(HYP)
        self.assertEqual(r["lookup_status"], "phrase_only")
        self.assertEqual(calls, [(phrase_query(HYP, HYP), x) for x in ("archive", "phrase")])
        self.assertEqual(r["generated"], HYP.replace("Wester", "Wyster"))
        self.assertNotIn("tool_calls", str(post.call_args.args[0]["messages"]))

    def test_lexical_credit(self):
        self.assertEqual(changed_spellings("The glen.", "The GLEN!"), ())
        self.assertEqual(changed_spellings("the glen", "the large glen"), ())
        self.assertEqual(changed_spellings("the Abby", "the Abbé"), ("abbe",))
        paths = ["Wester", "Wyster", "Wes", "Wyster Wyster", "Wyster"]
        costs = [1.0, 4.0, 3.0, 5.0, 6.0]
        self.assertEqual(adjusted_costs(paths, costs, ["wyster"], 0), costs)
        self.assertEqual(adjusted_costs(paths, costs, ["wyster"], 3), [1.0, 1.0, 3.0, 2.0, 3.0])
        self.assertEqual(adjusted_costs(paths, costs, ["wester"], 3), costs)
        for w in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                adjusted_costs(paths, costs, ["wyster"], w)
