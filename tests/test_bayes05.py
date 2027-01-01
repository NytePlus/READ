import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from eval.postedit import stage_name
from exp.chapter_sources import citations, project
from exp.postedit_context import causal_history
from exp.reflect_bayes05 import parser, run
from model.backends.chapter_sources import citation, excerpt, matched_title
from model.backends.grounded_postedit import GroundedPostEditor
from model.backends.public_library import book_url, plain_chapter
from model.backends.term_corpus import TermCorpus, build, separate
from model.backends.term_postedit import (
    approved,
    assemble,
    input_hash,
    planner,
    uncertain,
)
from model.probability.bayes05 import (
    UNIT,
    context,
    decode,
    normalize,
    validate_checkpoint,
)


class BayesTests(TestCase):
    def test_budget(self):
        self.assertEqual(context("Older A b c", "Rain, rain!", 3), "C\nRain Rain\n")
        self.assertEqual(context("a b", "one two three", 2), "\nTwo Three\n")
        self.assertEqual(context("上一章", "教学 语言 ASR", 4), "\n学 语言 Asr\n")
        self.assertEqual(context("old", "before\nbest", None, top=1), "Old\nBest\n")
        self.assertEqual(normalize("llm’s ASR; foo-bar."), "Llm S Asr Foo Bar")
        prompt = context("one two " * 900, "中英混合 " + ("book " * 100))
        self.assertEqual(len(UNIT.findall(prompt)), 160)
        with self.assertRaises(ValueError):
            context("", "", 0)

    def test_bayes_only(self):
        seg = dict(reads=[1, 2, 2, 6, 20], texts=["z", "b", "a", "b b b b b b b", "q"])
        loss = [15, 13, 13, 10, 0]
        text, trace = decode([seg], [loss])
        self.assertEqual(text, "q")
        self.assertEqual(trace[0]["costs"], [38.5, 34.5, 34.5, 31, 20])
        # No implicit acoustic gate or favored source, including after reordering.
        rev = {k: list(reversed(values)) for k, values in seg.items()}
        self.assertEqual(decode([rev], [loss[::-1]])[0], text)
        self.assertEqual(decode([seg], [[10, 0, 0, 0, 0]])[0], "a")
        for bad in ([float("inf")] * 5, [-0.1] * 5, [float("nan")] * 5, loss[:4]):
            with self.assertRaises(ValueError):
                decode([seg], [bad])
        with self.assertRaises(ValueError):
            decode([seg], [])
        with self.assertRaises(ValueError):
            decode([seg], [loss], float("inf"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser().parse_args(["--read-tau", "0.1"])

    def test_history(self):
        src = {"18_2_10": "end", "18_2_5": "b", "18_2_3": "a", "18_21_4": "other"}
        prev = causal_history("TALCS-test", src)
        self.assertEqual(prev["18_2_10"], (["18_2_3", "18_2_5"], "a\nb"))
        self.assertEqual(prev["18_2_5"][1], "a")
        self.assertEqual(prev["18_21_4"][1], "")
        self.assertFalse(any(v[1] for v in causal_history("ASRU-test", src).values()))
        with self.assertRaises(ValueError):
            causal_history("LS-clean", {"1-2-01": "a", "1-2-1": "b"})
        prev = causal_history("LS-other", {f"1-4-{k}": f"a{k}" for k in range(22)})
        self.assertEqual(prev["1-4-21"][0][0], "1-4-1")
        self.assertNotIn("a21", prev["1-4-21"][1])

    def test_checkpoint(self):
        with self.assertRaises(ValueError):
            validate_checkpoint(
                SimpleNamespace(model_type="qwen2", hidden_size=3584, num_hidden_layers=28, vocab_size=152064)
            )


class CitationTests(TestCase):
    def test_causal_manifest(self):
        def row(n):
            url = book_url(f"https://www.gutenberg.org/ebooks/{n}")
            return dict(chapter=dict(books=[url], stems=["bake"]))

        src = {"1-2-2": row(2), "1-2-1": row(1), "1-3-1": row(3), "1-2-3": row(4)}
        a = project("LS-other", src)
        self.assertEqual(set(a), {"1-2-2", "1-2-3"})
        self.assertEqual([j["url"] for j in a["1-2-3"]], [row(i)["chapter"]["books"][0] for i in (2, 1)])
        with self.assertRaises(ValueError):
            citations("LS-other", dict.fromkeys(src, "x"), src, None)
        with self.assertRaises(ValueError):
            plain_chapter("https://www.gutenberg.org.example.com/ebooks/4", ["abcd"])
        with self.assertRaises(ValueError):
            project("LS-other", {"1-2-1": {"chapter": {"books": ["bad"], "stems": []}}})

    def test_published_anchors(self):
        hit = dict(
            site="www.gutenberg.org",
            title="The life of Everett",
            url="https://www.gutenberg.org/ebooks/45",
            snippet="",
        )
        plan = dict(lookup=dict(query="Everett fragment"))
        self.assertEqual(matched_title("novel event", "an event", [plan, plan], [hit]), hit["title"])
        self.assertFalse(matched_title("novel event", "an event", [plan, {}], [hit]))
        self.assertFalse(matched_title("the life of Everett", "an event", [plan, plan], [hit]))
        self.assertEqual(citation([], {}, "Book"), "Book")
        self.assertEqual(citation([hit], {}, "Book"), hit["title"] + ".")
        self.assertEqual(
            excerpt("Everetts here", [dict(url="u", stems=["ever"], fragments=["Very far away."])]), ("", "")
        )
        with self.assertRaises(ValueError):
            GroundedPostEditor(save_chapter_sources=True)

    def test_offline_retrieval(self):
        self.assertFalse(separate("We saw a ship at sea", ["We saw one ship"]))
        self.assertFalse(separate("只有几个字", ["只有几个字"]))
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "cache.sqlite"
            docs = [
                "She painted the coastline blue",
                "The coastline looked familiar to him",
                "打开新的电脑窗口",
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                build(p, docs)
            index = TermCorpus(p)
            self.assertIn(docs[1], index.search("Remember our coastline"))
            self.assertNotIn(docs[0], index.search("She painted that coastline blue"))
            self.assertEqual(index.search("程序窗口已经退出"), [docs[2]])
            index.db.close()

    def test_no_search(self):
        call = Mock(side_effect=AssertionError)
        result = assemble(
            "ASRU-test", "英语教学", "", {}, "英语教学", "same", ["旧资料", "次优资料"], None, None, call
        )
        self.assertEqual(result["texts"], ["英语教学"])
        self.assertEqual(result["public_prior"], "次优资料\n旧资料")
        call.assert_not_called()
        self.assertTrue(uncertain("How to type", "How to write", {}))
        self.assertFalse(uncertain("我喜欢", "我喜欢", {}))
        self.assertFalse(approved("我的同学", "一个同学", "zh-en", "", {}))

    def test_mixed_private_filter(self):
        hyp = "早上的红色书包是他的"
        p = planner("zh-en", "")

        def request(kind, query):
            plan = dict(
                lookup=dict(kind=kind, query=query, cue="书包"), call_id="aaa", prompt_sha=p.fingerprint(hyp)
            )
            return approved(hyp, hyp, "zh-en", "", plan)

        self.assertEqual(request("name", "service desk"), "")
        self.assertEqual(request("term", "学生 学号"), "")
        self.assertEqual(request("term", "语言 词汇"), "语言 词汇")


class ProductionTests(TestCase):
    def test_production_input_and_hash(self):
        prior = Mock()
        prior.model.config = SimpleNamespace(
            model_type="qwen2", hidden_size=896, num_hidden_layers=24, vocab_size=151936
        )
        prior.losses.return_value = [[3, 3, 3, 3, 0]]
        prior.tokenizer.encode.side_effect = lambda t, **k: t.split()
        ds = "LS-clean"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / ds
            d.mkdir()

            def put(path, rows):
                path.write_text("".join(json.dumps(s) + "\n" for s in rows))

            ids = ["3-4-1", "3-4-2"]
            put(root / "in.jsonl", [dict(id=u, hyp=x) for u, x in zip(ids, ["history", "input"])])
            put(
                root / (ds + ".jsonl"),
                [
                    dict(
                        dataset=ds,
                        id=u,
                        texts=["x"],
                        request_sha256=input_hash(ds, x, h),
                        public_prior="Word",
                    )
                    for u, x, h in zip(ids, ["history", "input"], ["", "history"])
                ],
            )
            name = stage_name("segments", root, ds)
            put(
                d / (name + ".0.jsonl"),
                [dict(id=u, segments=[dict(reads=[1, 1, 1, 1, 2], texts=list("abcdx"))]) for u in ids],
            )
            args = SimpleNamespace(
                input=root / "in.jsonl",
                dataset=ds,
                llm_dir=root,
                run_dir=root,
                prior_transcripts=None,
                chapter_cache=None,
                max_units=160,
                out=root / "out.jsonl",
            )
            run(args, prior)
            self.assertEqual(
                [a.args[0] for a in prior.losses.call_args_list], ["\nWord\n", "History\nWord\n"]
            )
            self.assertTrue(all(not a.kwargs for a in prior.losses.call_args_list))
            self.assertEqual(
                [json.loads(x)["texts"] for x in args.out.read_text().splitlines()], [["x"], ["x"]]
            )

    def test_retrieval_only_half(self):
        from exp.reflect_bayes05 import halve_retrieval

        h = "Earliest history " * 180
        for ev, tail in [("", ""), ("Only", "Only"), ("Alpha Beta Gamma", "Beta Gamma"), ("甲乙 A B", "A B")]:
            before = halve_retrieval(h, ev)
            self.assertEqual(before, normalize(h) + "\n" + tail + "\n")
        full = context(h, "one two three", None)
        self.assertTrue(halve_retrieval(h, "one two three").startswith(full.split("\n")[0] + "\n"))
        args = (
            "--run-dir . --llm-dir . --input i --qwen-dir q --out o --dataset LS-other --hyp-history".split()
        )
        self.assertTrue(parser().parse_args(args + ["--halve-retrieval"]).halve_retrieval)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser().parse_args(args + ["--halve-retrieval", "--max-units", "160"])

    def test_public_lookup_without_gateway(self):
        from model.backends.term_postedit import identifier

        h = "如何学习语言知识"
        raw = dict(input_tokens=20, output_tokens=5, requests=1)
        lookup = dict(kind="term", query="语言 词汇", cue="语言")
        plan = dict(**raw, lookup=lookup, call_id="test01", prompt_sha=planner("zh-en", "").fingerprint(h))
        response = dict(
            status="ok",
            key=identifier(lookup["query"]),
            hits=[dict(site="example.org", title="语言 词汇", snippet="语言教学的术语与方法")],
        )
        values = ("ASRU-test", h, "", raw, h, "same", ["检索信息"], plan, response)
        fail = Mock(return_value=dict(failure="tool_declined"))
        fallback = assemble(*values, fail)
        self.assertEqual(fallback["texts"], [h])
        fail.assert_called_once()
        self.assertEqual(fallback["web_status"], "integration_failed")
        call = Mock(
            return_value=dict(
                requests=3, input_tokens=80, output_tokens=19, finish="stop", generated="如何学习语言学知识"
            )
        )
        final = assemble(*values, call)
        call.assert_called_once()
        self.assertEqual(final["texts"], ["如何学习语言学知识"])
        self.assertEqual(final["integration"], dict(input_tokens=40, output_tokens=9, requests=1))
        self.assertTrue(final["public_prior"].startswith("检索信息\n"))
        with self.assertRaises(ValueError):
            assemble(*values[:-1], dict(response, key="stale"), fail)
        fail.assert_called_once()
        with self.assertRaises(ValueError):
            plain_chapter("https://www.gutenberg.org/ebooks/43", ["abcd"] * 5)
