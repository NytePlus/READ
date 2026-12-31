# 实验目的：比较实时检索摘要、额外来源查询、公共图书正文三种证据对同一第五路的作用。
# Runs | sentences/run | references in model input
#    3 |            24 | 0
import json
import os
import resource
import sys

from audit_live24 import LIVE, read, run, fetch_rows
from model.backends.public_sources import close_passages, prefixes, ranked_sources, source_query, SOURCE_CHECK
from model.backends.llm_postedit import DeepSeekPostEditor


def base_sources(a, b, root):
    rows = fetch_rows(root / a)
    retry = fetch_rows(root / b)
    assert retry.keys() == {k for k, v in rows.items() if not v["hits"]}
    for k, v in retry.items():
        assert v["query"] == rows[k]["query"]
    rows.update(retry)
    return rows


class Sources:
    def __init__(self, mode, root=LIVE, *, distinct=False):
        self.distinct = distinct
        self.root = root
        self.mode = mode
        self.base = base_sources("r1.jsonl", "fallback.jsonl", root)
        self.extra = base_sources("title.jsonl", "titlefallback.jsonl", root)
        self.library = {}
        if mode in ("books", "matched", "attest", "extract", "focused", "single"):
            for file in ["library.jsonl", "library-more.jsonl"]:
                p = root / file
                if not p.exists():
                    continue
                for item in map(json.loads, p.read_text().splitlines()):
                    key = (item["n"], item["url"])
                    assert key not in self.library
                    self.library[key] = item["fragments"]

    def __call__(self, item, docs):
        n, _, q, draft, _, plan = item
        h, d = q["current"], draft["generated"]
        src = read(LIVE / "plans" / f"{n}.json")
        editor = DeepSeekPostEditor(web="check", system_prompt=SOURCE_CHECK, history=q["history"])
        assert editor.fingerprint(h) == src["key"]
        alt = src["plan"]
        query = source_query(h, d, plan, alt)
        base = {k: v["hits"] for (i, k), v in self.base.items() if i == n}
        extra = {k: v["hits"] for (i, k), v in self.extra.items() if i == n}
        assert all(self.extra[n, k]["query"] == query for k in extra)

        def lookup(url, stems):
            assert stems == prefixes(plan, alt)
            return (
                self.library[n, url]
                if self.mode in ("books", "matched", "attest", "extract", "focused", "single")
                else []
            )

        docs = ranked_sources(
            h,
            d,
            q["history"],
            base,
            extra,
            prefixes(plan, alt),
            lookup,
            precise=self.mode in ("matched", "attest", "extract", "focused", "single"),
        )
        return close_passages(h, d, docs) if self.distinct else docs


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    for mode in sys.argv[1:]:
        assert mode in ("source", "books", "matched", "attest", "extract", "focused", "single")
        run(mode, [LIVE / "r1.jsonl", LIVE / "fallback.jsonl"], Sources(mode))
