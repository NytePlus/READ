# 实验目的：对没有可信书证的输入重查公开版次，复用相同输入的 Flash 响应，保持首轮与重试隔离。
# Base roles | additional enabled roles | hypotheses per example
#        119 | only unresolved cues      | 1
"""A public edition lookup is keyed by the current checked query and utterance only."""

import argparse
import json
import os
import resource
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_live24 import LIVE, prepare, read, store, verify, fetch_rows
from audit_live24_enrich import Sources
from audit_live24_number import freeze
from audit_live24_replay import compare
from model.backends.grounded_postedit import GroundedPostEditor
from model.backends.public_sources import prefixes


class EditionSources(Sources):
    def __init__(self, source, additional, dest, *, distinct):
        super().__init__("single", source, distinct=distinct)
        self.root = dest
        self.editions = {}
        for filename in ("editions.jsonl", "term.jsonl"):
            file = additional / filename
            if file.is_file():
                self.editions.update(fetch_rows(file))
        # Fragments may be shared only for the identical sentence, cue and canonical book URL.
        for filename in ("library.jsonl", "extra-books.jsonl"):
            for item in map(json.loads, (additional / filename).read_text().splitlines()):
                self.library.setdefault((item["n"], item["url"]), item["fragments"])
        self.traces = {}

    def __call__(self, item, docs):
        n, _, q, draft, _, plan = item
        source_plan = read(LIVE / "plans" / f"{n}.json")["plan"]
        calls = []

        def fetch(query, scope):
            if scope in ("edition", "term"):
                source = self.editions
            elif scope.startswith("source_"):
                source = self.extra
            else:
                source = self.base
            r = source[n, scope.removeprefix("source_")]
            assert query == r["query"]
            calls.append(scope)
            return r["hits"]

        def book(url, keys):
            assert keys == prefixes(plan, source_plan)
            return self.library[n, url]

        editor = GroundedPostEditor(
            history=q["history"],
            provider_id="replay",
            edition_retry=True,
            lookup=fetch,
            read_fragments=book,
            distinct_excerpts=self.distinct,
        )
        docs, stats = editor.collect(q["current"], draft["generated"], plan, source_plan)
        assert stats["searches"] == len(calls) and stats["failed_searches"] == 0
        self.traces[n] = dict(n=n, calls=calls, **stats)
        return docs


def generate(source, additional, dest, distinct):
    snap = EditionSources(source, additional, dest, distinct=distinct)
    items = list(prepare())
    with ThreadPoolExecutor(3) as pool:
        rows = list(
            pool.map(
                lambda item: verify(item, sources=snap.base, dest=dest / "single", name="single", extra=snap),
                items,
            )
        )
    store(dest / "single" / "candidates.json", rows)
    store(dest / "attempts.json", [snap.traces[n] for n in sorted(snap.traces)])
    freeze(dest)
    checks = [compare(x, snap) for x in items]
    stats = Counter()
    for calls, books, row in checks:
        stats.update(
            queries=calls,
            books=len(books),
            supplement=row["edition_queries"],
            accepted=int(row["edition_used"]),
            triggered=int(row["edition_queries"] > 0),
        )
    print("verified", dest.name, len(rows), dict(stats))


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("additional")
    p.add_argument("dest")
    p.add_argument("--distinct", action="store_true")
    args = p.parse_args()
    generate(LIVE / args.source, LIVE / args.additional, LIVE / args.dest, args.distinct)
