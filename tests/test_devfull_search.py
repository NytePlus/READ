"""No network, credentials or checkpoints required."""

import gzip
import json
import os
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from exp.chapter_sources import project
from model.backends import public_library, searxng_search as sx
from model.backends.live_search import public_hits

with (
    patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "exp/tmp"), *sys.path]),
    patch.dict(os.environ, {"FULL05": "/unused-full", "DEVFULL": "/unused-dev"}),
):
    from audit_devfull_citation import without_one
    import audit_devfull_evidence as evidence
    import audit_devfull_web as web
    from audit_devfull_prepare import causal, group
    from audit_devfull_repeat import check_origin, matched_contexts


class SourceTests(TestCase):
    def test_omissions_preserve_the_frozen_response_and_other_roles(self):
        hits = [dict(title=t) for t in ("one", "two", "three")]
        frozen = {"results": {"archive": {"hits": [dict(title="other")]}, "source_archive": {"hits": hits}}}
        trials = list(without_one(frozen, "source_archive"))
        self.assertEqual([i for i, _ in trials], [1, 2, 3])
        for i, trial in trials:
            self.assertEqual(trial["results"]["archive"], frozen["results"]["archive"])
            self.assertEqual(trial["results"]["source_archive"]["hits"], hits[: i - 1] + hits[i:])
        trials[0][1]["results"]["source_archive"]["hits"][0]["title"] = "changed"
        self.assertEqual([r["title"] for r in hits], ["one", "two", "three"])
        self.assertEqual(trials[2][1]["results"]["source_archive"]["hits"], hits[:2])

    def test_history_uses_only_earlier_transcripts_in_same_chapter(self):
        inputs = {f"2-3-{i}": "hyp" for i in reversed(range(23))}
        inputs["2-4-0"] = "hyp"
        labels = {u: "previous " + u for u in inputs}
        labels["2-3-1"] = ""
        data = {q["id"]: q for q in causal("LS-clean", inputs, labels)}
        self.assertEqual(data["2-3-0"]["history"], "")
        self.assertEqual(data["2-4-0"]["history"], "")
        self.assertEqual(data["2-3-2"]["preceding"], ["2-3-0"])
        last = data["2-3-22"]
        self.assertEqual(last["preceding"], [f"2-3-{i}" for i in range(2, 22)])
        self.assertEqual(last["history"].splitlines(), [labels[p] for p in last["preceding"]])
        self.assertEqual(last["hyp"], "hyp")
        with self.assertRaises(ValueError):
            list(causal("LS-clean", {"1-1-01": "", "1-1-1": ""}, {}))

    def test_unordered_asru_never_crosses_recordings(self):
        inputs = {"shared-1": "a", "shared-2": "b"}
        for q in causal("ASRU-test", inputs, {}):
            self.assertEqual(q["history"], "")
            self.assertEqual(q["preceding"], [])
        meta = dict(books=[public_library.book_url("https://gutenberg.org/ebooks/100")], stems=["poem"])
        self.assertEqual(project("ASRU-test", {u: dict(chapter=meta) for u in inputs}, order=group), {})

    def test_mixed_speech_only_permits_public_terms_from_planner(self):
        term = "calculus definition"
        row = {"spell": {"lookup": {"kind": "term", "query": term}}, "source": {}}

        def check(q):
            return evidence.allowed("ASRU-test", "current sentence", "corrected sentence", q, "general", row)

        self.assertTrue(check(term))
        self.assertFalse(check("grammar definition"))
        row["spell"]["lookup"]["kind"] = "person"
        self.assertFalse(check(term))
        for q in ("张老师 术语", "member 12345 spelling", "current sentence", "a@b.net", "密码 定义"):
            row["spell"]["lookup"] = {"kind": "term", "query": q}
            self.assertFalse(check(q))

    def test_chapter_batch_matches_single_url(self):
        url = public_library.book_url("https://gutenberg.org/ebooks/100")
        mapping = {"colu": ["first", "same"], "inte": ["same", "second"]}
        with (
            patch.object(public_library, "chapter_text", return_value="content"),
            patch.object(public_library, "fragments", side_effect=lambda _, keys: mapping[keys[0]]),
        ):
            single = public_library.plain_chapter(url, ["inte", "colu"])
            with patch.object(web, "chapter_text", return_value="content"), patch.object(web, "last", 0):
                result = web.publication(("chapters", url, (("colu",), ("inte", "colu"))))
        self.assertEqual(result["fragments"]["inte,colu"], single)
        self.assertEqual(single, ["same", "second", "first"])
        self.assertEqual(result["fragments"]["colu"], mapping["colu"])


class SearchTests(TestCase):
    def test_ddgs_default_and_no_implicit_fallback(self):
        with (
            patch.object(web, "PORT"),
            patch.object(web, "SEARCH_ID"),
            patch.object(web.time, "sleep"),
            patch.object(sx, "fetch") as http,
        ):
            web.configure(12345)
            self.assertEqual((web.SEARCH_ID, web.PORT), (sx.SEARCH_ID, 12345))
            web.configure(None)
            self.assertEqual((web.SEARCH_ID, web.PORT), (web.DDGS_ID, None))
            with patch.object(web, "search_web", side_effect=OSError) as lookup:
                self.assertEqual(web.lookup_once(("source_archive", "Book title"))["status"], "error")
                lookup.assert_called_once_with("Book title", archive=True, source=True)
            with patch.object(web, "search_edition", return_value=[]) as lookup:
                response = web.lookup_once(("edition", "Book title"))
                self.assertEqual(response["status"], "empty")
                self.assertNotIn("attempts", response)
                lookup.assert_called_once_with("Book title", "edition")
            http.assert_not_called()

    def test_success_does_not_query_another_engine(self):
        hits = [{"site": "www.gutenberg.org"}]
        with patch.object(sx, "fetch", return_value=(hits, "ok")) as m:
            got, status, attempts = sx.lookup(12345, "edition", "Book title")
        self.assertEqual((got, status), (hits, "ok"))
        m.assert_called_once_with(12345, "bing", "Book title site:gutenberg.org", True, True)
        self.assertEqual(attempts, [{"engine": "bing", "status": "ok"}])

    def test_only_one_fallback_and_no_fictitious_empty(self):
        for a, b, status in [
            ("empty", "upstream_error", "empty"),
            ("malformed", "upstream_error", "error"),
            ("transport_error", "empty", "empty"),
        ]:
            with patch.object(sx, "fetch", side_effect=[([], a), ([], b)]) as m:
                hits, got, calls = sx.lookup(12345, "source_archive", "Book title")
            self.assertEqual((hits, got), ([], status))
            self.assertEqual([d["engine"] for d in calls], ["mwmbl", "bing"])
            self.assertEqual(m.call_count, 2)
            self.assertEqual(m.call_args_list[0].args[2], "Book title site:gutenberg.org")
            self.assertEqual(
                m.call_args_list[1].args[2], "Book title (site:gutenberg.org OR site:wikisource.org)"
            )

    def test_public_query_bounds_before_network(self):
        with patch.object(sx, "fetch") as m:
            for scope, q in [
                ("unknown", "book"),
                ("archive", "a b c d e f g"),
                ("term", "https://example.org"),
            ]:
                with self.assertRaises(ValueError):
                    sx.lookup(12345, scope, q)
            m.assert_not_called()
        for q in ("123456", "secret token", "one two three four five six seven", "a@b.net"):
            with self.assertRaises(ValueError):
                web.validate(dict(calls=[("general", q)], stems=[]))
        with self.assertRaises(ValueError):
            web.validate(dict(calls=[("general", "valid terms")], stems=[], history="past"))

    def test_local_only_and_shared_acceptance_filter(self):
        examples = [
            "https://www.gutenberg.org/ebooks/100",
            "https://evilgutenberg.org/ebooks/100",
            "https://user@www.gutenberg.org/ebooks/100",
            "https://en.wikisource.org/wiki/Novel",
            "https://gutenberg.org.example.com/ebooks/100",
        ]
        hits = [dict(url=u, title="Book", content="Public", engine="bing") for u in examples]
        resp = Mock()
        resp.json.return_value = dict(results=hits)
        mock = SimpleNamespace(post=Mock(return_value=resp), HTTPError=OSError)
        with patch.dict(sys.modules, {"httpx": mock}):
            with self.assertRaises(ValueError):
                sx.fetch(80, "bing", "Book", True, True)
            for library, expected in [(True, 1), (False, 2)]:
                accepted, status = sx.fetch(12345, "bing", "Book", True, library)
                baseline = public_hits(
                    [dict(href=u, title="Book", body="Public") for u in examples],
                    archive=True,
                    library_mode=library,
                )
                self.assertEqual(accepted, baseline)
                self.assertEqual(len(accepted), expected)
                self.assertEqual(status, "ok")
            self.assertEqual(mock.post.call_args.args[0], "http://127.0.0.1:12345/search")
            self.assertFalse(mock.post.call_args.kwargs["trust_env"])
            with self.assertRaises(ValueError):
                sx.fetch(12345, "brave", "Book", False, False)

    def test_projection_refuses_foreign_cached_candidate(self):
        q = dict(id="one", hyp="tune", history="")
        from audit_devfull_plan import editor

        fp = editor(q, provider_id=evidence.PROVIDER).fingerprint(q["hyp"])
        c = dict(id="one", search_provider=evidence.PROVIDER, request_sha256=fp)
        check_origin(q, dict(id="one", candidate=c))
        for field in c:
            with self.assertRaises(ValueError):
                check_origin(q, dict(id="one", candidate=dict(c, **{field: "other"})))

    def test_equal_histories_never_expand_the_search_text(self):
        a = "Past History\nOne Two\n"
        b = "History\nThree Four Five\n"
        results = dict(matched_contexts(a, b))
        self.assertEqual(results["short_archive"], "History\nOne Two\n")
        self.assertEqual(results["short_live"], b)
        self.assertEqual(results["long_archive"], a)
        self.assertEqual(results["long_live"], "Past History\nFour Five\n")
        self.assertEqual(results["equal_live"], "History\nFour Five\n")
        empty = dict(matched_contexts("\n\n", b))
        self.assertEqual(empty["equal_live"], "\n\n")
        with self.assertRaises(AssertionError):
            list(matched_contexts(a, "Unrelated\nThree\n"))

    def test_cache_retries_only_failures(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("create table requests(k text primary key,result text)")
            key = ["archive", "book"]
            web.put(db, key, dict(status="error"))
            web.put(db, key, dict(status="empty"))
            self.assertEqual(web.load(db, key), dict(status="empty"))
            with self.assertRaises(ValueError):
                web.put(db, key, dict(status="ok"))
            self.assertEqual(web.load(db, key), dict(status="empty"))

    def test_replay_refuses_incomplete_or_foreign_responses(self):
        job = dict(calls=[["general", "public topic"]], stems=[])
        key = evidence.digest(job)
        self.assertEqual(key, web.digest(job))
        with TemporaryDirectory() as tmp, patch.object(evidence, "WEB", Path(tmp)):
            (Path(tmp) / "test.req").write_text(json.dumps(job) + "\n")
            valid = dict(
                key=key, provider=evidence.SEARCH_ID, results={"general": {"hits": [], "status": "empty"}}
            )

            def answer(response):
                with gzip.open(Path(tmp) / "test.ans.gz", "wt") as f:
                    f.write(json.dumps(response) + "\n")
                return evidence.replies("test")

            for change in (dict(provider="another"), dict(results={}), dict(key="unknown")):
                with self.assertRaises(ValueError):
                    answer(dict(valid, **change))
            self.assertEqual(answer(valid), {key: valid})
