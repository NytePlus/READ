"""Reference-free fixtures for the optional public post-edit and scoring policies."""

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from exp.postedit import candidate
from model.backends import llm_postedit as api
from model.backends.grounded_postedit import GroundedPostEditor
from model.backends.public_library import book_url, fragments, requested_books
from model.backends.public_sources import SOURCE_CHECK, grounded_cues
from model.backends.source_number import NUMBER_PROMPT, check_number, inflection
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
        self.assertNotIn("changed_spellings", row)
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


BOOK = dict(DOC, site="www.gutenberg.org", url="https://www.gutenberg.org/ebooks/112")


class TestGrounded(unittest.TestCase):
    def test_rank_ten_before_overlap_filter_and_context(self):
        from model.backends.chapter_sources import citation
        from model.backends.public_sources import close_passages
        from model.probability.bayes05 import UNIT, context

        # Deduplicate the strongest hit before truncation, then reject its near-copy title.
        hits = [dict(BOOK, title=f"garden {n}", snippet="") for n in range(1, 13)]
        hits[0]["title"] = "visitor from Wester wandered"
        hits.insert(1, dict(hits[0]))
        ranked = evidence(HYP, HYP, "", hits)
        self.assertEqual(len(ranked), 10)
        self.assertEqual(ranked[-1]["title"], "garden 10")

        filtered = close_passages(HYP, HYP, ranked)
        self.assertEqual([d["title"] for d in filtered], [f"garden {n}" for n in range(2, 11)])
        prior = citation(filtered, {})
        self.assertEqual(prior.splitlines(), [f"garden {n}." for n in range(10, 1, -1)])
        prompt = context("history " * 210, prior)
        self.assertEqual(len(UNIT.findall(prompt)), 160)
        self.assertIn("Garden 10", prompt.splitlines()[1])

    @patch.object(api, "_post")
    def test_merge_keeps_ten_but_each_query_still_contributes_at_most_five(self, post):
        post.side_effect = [answer(HYP), answer(call=lookup()), answer(call=lookup())]

        def search(query, scope):
            return [
                dict(site="en.wikisource.org", title=f"garden {scope} {i}", snippet="") for i in range(1, 8)
            ]

        editor = GroundedPostEditor(
            lookup=search,
            provider_id="fixture",
            save_public_prior=True,
            distinct_excerpts=True,
            save_chapter_sources=True,
        )
        result = editor.generate(HYP)
        self.assertEqual(result["searches"], 5)
        self.assertEqual(result["results"], 10)
        self.assertEqual(
            result["public_prior"].splitlines(),
            [f"garden {scope} {i}." for scope in ("archive", "source_archive") for i in range(5, 0, -1)],
        )
        self.assertEqual(post.call_count, 3)

    def test_seventh_ranked_library_hit_reaches_the_context(self):
        from model.backends.chapter_sources import citation
        from model.backends.public_sources import ranked_sources

        news = [dict(DOC, title=f"garden visitor {i}", snippet="") for i in range(6)]
        book = dict(BOOK, title="garden stories", snippet="")
        docs = ranked_sources(
            HYP, HYP, "", {"archive": [book], "general": news[:5]}, {"general": news[5:]}, [], self.fail
        )
        self.assertEqual(docs[6], book)
        self.assertEqual(citation(docs, {}), "garden stories.")

    def test_rank_limit_only_invalidates_the_finished_candidate(self):
        editor = GroundedPostEditor(provider_id="fixture", save_public_prior=True)
        key, plan = editor.fingerprint(HYP), editor.plan_fingerprint(HYP)
        with patch("model.backends.public_postedit.RANKED_DOCUMENT_LIMIT", 5):
            self.assertEqual(editor.plan_fingerprint(HYP), plan)
            self.assertNotEqual(editor.fingerprint(HYP), key)

    def test_only_numeric_published_books(self):
        canonical = "https://www.gutenberg.org/files/112/112-h/112-h.htm"
        for url in (BOOK["url"], canonical, "https://gutenberg.org/cache/epub/112/pg112-images.html"):
            self.assertEqual(book_url(url), canonical)
        for url in (
            "https://gutenberg.org.example/ebooks/112",
            "https://user@gutenberg.org/ebooks/112",
            "http://gutenberg.org/ebooks/112",
            "https://gutenberg.org/files/112/45-h/112-h.htm",
            "https://gutenberg.org:999/ebooks/112",
            "https://localhost/ebooks/112",
        ):
            self.assertIsNone(book_url(url))
        self.assertEqual(requested_books([BOOK] * 12, ["west"]), [canonical])
        self.assertFalse(requested_books([BOOK], []))
        self.assertFalse(fragments("Wester walks home", ["*"]))
        self.assertTrue(fragments("Wester walks home", ["west"]))

    @patch.object(api, "_post")
    def test_pipeline(self, post):
        self.assertLessEqual(max(map(len, (NUMBER_PROMPT, SOURCE_CHECK, api.CITE_PROMPT))), 40)
        post.side_effect = [
            answer(HYP),
            answer(call=lookup()),
            answer(call=lookup("garden visitor")),
            answer("Wyster"),
        ]
        calls = []

        def search(query, scope):
            self.assertNotIn(HYP, query)
            self.assertNotIn("previous", query)
            calls.append(scope)
            return [BOOK]

        editor = GroundedPostEditor(history="previous", lookup=search, provider_id="example")
        with patch("model.backends.grounded_postedit.book_text") as network:
            result = editor.generate(HYP)
            network.assert_not_called()
        self.assertEqual(calls, ["archive", "general", "phrase", "source_archive", "source_general"])
        plans = [call.args[0] for call in post.call_args_list[1:3]]
        self.assertEqual([p["messages"][0]["content"] for p in plans], [api.CHECK_PROMPT, SOURCE_CHECK])
        self.assertEqual(plans[0]["messages"][1:], plans[1]["messages"][1:])
        for p in plans:
            self.assertEqual(p["tool_choice"]["function"]["name"], "search_web")
            self.assertFalse(p["parallel_tool_calls"])
            self.assertNotRegex(p["messages"][0]["content"], "当前句|纠正转写|输出")
        self.assertEqual(result["generated"], HYP.replace("Wester", "Wyster"))
        self.assertEqual((result["requests"], result["searches"], result["verified_count"]), (4, 5, 1))
        self.assertNotIn("public_prior", result)
        self.assertNotEqual(editor.fingerprint(HYP), replace(editor, save_public_prior=True).fingerprint(HYP))
        payload = post.call_args.args[0]
        self.assertNotIn("tools", payload)
        self.assertNotIn(HYP, str(payload))
        self.assertNotIn("previous", str(payload))
        self.assertIn("Wyster", str(payload))
        self.assertNotIn("never-forward", str(payload))

    @patch.object(api, "_post")
    def test_draft_survives_no_search(self, post):
        post.side_effect = [answer(HYP), answer(call=lookup()), answer(call=lookup())]

        def timeout(*_):
            raise TimeoutError()

        editor = GroundedPostEditor(lookup=timeout, provider_id="offline", save_public_prior=True)
        raw = editor.generate(HYP)
        self.assertEqual((raw["generated"], raw["public_prior"]), (HYP, ""))
        self.assertEqual((raw["requests"], raw["failed_searches"]), (3, 5))

    def test_only_grounded_cues(self):
        self.assertFalse(grounded_cues(HYP, HYP, {}, [DOC]))
        self.assertEqual(grounded_cues(HYP, HYP, {}, [BOOK]), {"wester"})
        self.assertFalse(grounded_cues(HYP, HYP, {"lookup": {"cue": "Wester returned"}}, [DOC]))

    @patch("model.backends.source_number._post")
    def test_number_needs_two_anchors_and_unambiguous_confirmation(self, post):
        text = "That visitor likes her dog and returns."
        self.assertIsNone(inflection(text, [dict(BOOK, snippet="visitor likes her dogs and")]))
        text = "The visitor likes dog and cat."
        doc = dict(BOOK, snippet="likes dogs and")
        self.assertIsNone(inflection(text, [dict(doc, site="elsewhere.example")]))
        self.assertIsNone(inflection(text, [dict(BOOK, snippet="likes dogs or")]))
        self.assertIsNone(inflection(text, [dict(BOOK, snippet="likes dogs and likes fish")]))
        post.side_effect = [answer("birds"), answer("dogs")]
        self.assertEqual(check_number(text, [doc], "DUMMY")[0], text)
        self.assertEqual(check_number(text, [doc], "DUMMY")[0], "The visitor likes dogs and cat.")

    @patch.object(api, "_post")
    def test_edition_retry_is_conditional_and_bounded(self, post):
        from model.backends.live_search import edition_queries

        self.assertEqual(edition_queries("garden visitor"), [("garden visitor", "edition")])
        self.assertEqual(
            edition_queries("Wester visitor garden"),
            [("Wester visitor garden", "edition"), ('"Wester"', "term")],
        )
        for has_source, retry, expected in ((True, True, 0), (False, False, 0), (False, True, 2)):
            with self.subTest(has_source=has_source, retry=retry):
                post.side_effect = [
                    answer(HYP),
                    answer(call=lookup()),
                    answer(call=lookup("garden visitor")),
                    answer("Wyster"),
                ]
                calls = []

                def search(query, scope):
                    calls.append((query, scope))
                    return [BOOK] if has_source or scope == "term" else []

                editor = GroundedPostEditor(lookup=search, provider_id="fixture", edition_retry=retry)
                other = replace(editor, edition_retry=not retry)
                self.assertNotEqual(editor.fingerprint(HYP), other.fingerprint(HYP))
                result = editor.generate(HYP)
                self.assertEqual(result["edition_queries"], expected)
                self.assertEqual(result["edition_used"], bool(expected))
                self.assertEqual(result["searches"], 5 + expected)
                self.assertEqual(
                    result["generated"], HYP.replace("Wester", "Wyster") if has_source or retry else HYP
                )
                if expected:
                    self.assertEqual(calls[-2:], edition_queries("Wester visitor garden"))

    @patch.object(api, "_post")
    def test_untrusted_supplement_does_not_displace_existing_source(self, post):
        post.side_effect = [answer(HYP), answer(call=lookup()), answer(call=lookup()), answer("Wyster")]

        def search(query, scope):
            if scope in ("term", "edition"):
                return [dict(DOC, title="Distractor", url="https://archive.example/")]
            return [DOC]

        editor = GroundedPostEditor(
            lookup=search, provider_id="fixture", edition_retry=True, save_public_prior=True
        )
        raw = editor.generate(HYP)
        self.assertEqual(raw["edition_queries"], 2)
        self.assertFalse(raw["edition_used"])
        self.assertIn(DOC["title"], raw["public_prior"])
        self.assertNotIn("Distractor", raw["public_prior"])

    def test_distinct_excerpts(self):
        from model.backends.public_sources import close_passages

        doc = dict(BOOK, snippet="visitor from Wyster returned")
        self.assertEqual(close_passages(HYP, HYP, [doc]), [dict(doc, snippet="")])
        self.assertEqual(close_passages(HYP, HYP, [dict(doc, title=doc["snippet"])]), [])
        self.assertEqual(close_passages(HYP, HYP, [BOOK, BOOK]), [BOOK])
