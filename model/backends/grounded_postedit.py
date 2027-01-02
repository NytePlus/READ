"""Source-backed correction for opt-in public English inputs only."""

from __future__ import annotations

import hashlib
import http.client
import json
from collections.abc import Callable
from dataclasses import dataclass, field

from model.backends.live_search import (
    SEARCH_ID,
    archive_host,
    edition_queries,
    search_edition,
    search_web,
)
from model.backends.llm_postedit import CITE_PROMPT, DeepSeekPostEditor
from model.backends.public_library import book_text, book_url, fragments
from model.backends.public_postedit import PublicPostEditor
from model.backends.public_sources import (
    SOURCE_CHECK,
    close_passages,
    grounded_cues,
    prefixes,
    ranked_sources,
    source_query,
)
from model.backends.source_number import NUMBER_PROMPT, check_number
from model.backends.spelling import RANKED_DOCUMENT_LIMIT, link_sources


def passages(documents, links):
    """A common, candidate-independent LM context, with the best hit last."""
    docs = (list(links.values()) or documents)[:RANKED_DOCUMENT_LIMIT]
    return "\n".join(dict.fromkeys((d["title"] + ". " + d["snippet"]).strip() for d in reversed(docs)))


@dataclass(frozen=True)
class GroundedPostEditor(PublicPostEditor):
    """One draft, two tool plans, attested spellings and a narrow inflection check.

    Injected lookups are offline by default. Only the live DDGS client can
    trigger a network book fetch. Neither documents nor queries go to logs.
    """

    read_fragments: Callable[[str, list[str]], list[str]] | None = field(default=None, repr=False)
    save_public_prior: bool = False
    distinct_excerpts: bool = False
    edition_retry: bool = False
    save_chapter_sources: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.save_chapter_sources and not self.save_public_prior:
            raise ValueError("Chapter sources require a public prior")
        if self.read_fragments is not None and (
            not callable(self.read_fragments) or self.provider_id == SEARCH_ID
        ):
            raise ValueError("Use a cache-specific provider ID for custom book excerpts")

    def _source(self):
        return DeepSeekPostEditor(
            web="check", key_env=self.key_env, system_prompt=SOURCE_CHECK, history=self.history
        )

    def plan_fingerprint(self, hyp):
        payload = [
            "public-source-v2",
            super().plan_fingerprint(hyp),
            self._source().fingerprint(hyp),
            CITE_PROMPT,
            NUMBER_PROMPT,
            self.save_public_prior,
        ]
        if self.edition_retry:
            payload.append("edition-retry-v1")
        if self.distinct_excerpts:
            payload.append("distinct-4-v1")
        if self.save_chapter_sources:
            payload.append("chapter-books-v1")
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()

    def collect(self, hyp, draft, plan, source_plan):
        """Run the five bounded query scopes, or replay a complete search snapshot."""
        queries = self.queries(hyp, draft, plan)
        if "lookup" in source_plan:
            src = self._source()
            if source_plan.get("prompt_sha") != src.fingerprint(hyp):
                raise ValueError("Mismatched source plan")
            src._verified_call(hyp, source_plan)
        try:
            second = source_query(hyp, draft, plan, source_plan)
        except ValueError:
            second = ""
        if second:
            queries.extend([(second, "source_archive"), (second, "source_general")])
        base, extra = {}, {}
        search_hits = []
        count = errors = books = 0
        for query, scope in queries:
            if not query:
                continue
            count += 1
            is_source = scope.startswith("source_")
            bucket = extra if is_source else base
            kind = scope.removeprefix("source_")
            try:
                if self.lookup is None:
                    hits = search_web(query, archive=kind == "archive", source=is_source)
                else:
                    hits = self.lookup(query, scope)
                if not isinstance(hits, list):
                    raise ValueError("Expected a list of public results")
                bucket[kind] = [
                    hit
                    for hit in hits[:5]
                    if isinstance(hit, dict)
                    and all(isinstance(hit.get(k), str) for k in ("title", "snippet", "site"))
                ]
                search_hits.extend(bucket[kind])
            except (OSError, ValueError, http.client.HTTPException):
                errors += 1

        def fetch_book(url, stems):
            nonlocal books
            if self.read_fragments is not None:
                books += 1
                return self.read_fragments(url, stems)
            if self.lookup is not None:
                return []
            books += 1
            return fragments(book_text(url), stems)

        stems = prefixes(plan, source_plan)
        loaded = {}

        def read(url, keys):
            if url not in loaded:
                loaded[url] = fetch_book(url, keys)
            return loaded[url]

        def rank(first, second):
            docs = ranked_sources(hyp, draft, self.history, first, second, stems, read)
            return close_passages(hyp, draft, docs) if self.distinct_excerpts else docs

        def published(docs):
            permitted = grounded_cues(hyp, draft, plan, docs)
            return any(
                k in permitted and archive_host(doc["site"])
                for k, doc in link_sources(hyp, draft, docs).items()
            )

        docs = rank(base, extra)
        edition_queries_sent = 0
        edition_used = False
        primary = queries[0][0]
        if self.edition_retry and primary and stems and not published(docs):
            more = []
            for query, scope in edition_queries(primary):
                count += 1
                edition_queries_sent += 1
                try:
                    hits = search_edition(query, scope) if self.lookup is None else self.lookup(query, scope)
                    if not isinstance(hits, list):
                        raise ValueError("Expected public search results")
                    more.extend(
                        h
                        for h in hits[:8]
                        if isinstance(h, dict)
                        and all(isinstance(h.get(k), str) for k in ("site", "title", "snippet", "url"))
                    )
                except (ValueError, OSError, http.client.HTTPException):
                    errors += 1
            search_hits.extend(more)
            supplementary = rank({"archive": more}, {})
            if published(supplementary):
                docs = supplementary
                edition_used = True
        stats = dict(
            searches=count,
            failed_searches=errors,
            public_books=books,
            results=len(docs),
            edition_queries=edition_queries_sent,
            edition_used=edition_used,
        )

        if self.save_chapter_sources:
            from model.backends.chapter_sources import matched_title

            books = dict.fromkeys(b for h in search_hits if (b := book_url(h.get("url", ""))))
            stats["chapter"] = {"books": list(books)[:3], "stems": stems}
            stats["fallback_title"] = matched_title(hyp, draft, (plan, source_plan), search_hits)
        return docs, stats

    def generate(self, hyp):
        direct, check = self._editors()
        draft = direct.generate(hyp)
        text = draft["generated"]
        if draft["finish"] != "stop" or not text.strip():
            if self.save_public_prior:
                draft = dict(draft, public_prior="", search_provider=self.provider_id)
            return draft
        plan = check.plan(hyp)
        other = self._source().plan(hyp)
        docs, stats = self.collect(hyp, text, plan, other)
        return self.finish_collected(hyp, draft, plan, other, docs, stats)

    def finish_collected(self, hyp, draft, plan, other, docs, stats):
        """Finish the same statement after collect(), including on a separate gateway host."""
        _, check = self._editors()
        text = draft["generated"]
        stats = dict(stats)
        if "chapter" in stats:
            stats["chapter"] = dict(stats["chapter"])
        eligible = grounded_cues(hyp, text, plan, docs)
        result = check.verify_edits(
            hyp, draft, plan, docs, extract=True, citation_only=True, eligible=eligible
        )
        result["generated"], number = check_number(result["generated"], docs, self.key_env)
        for usage in (other, number):
            if usage is not None:
                for k in ("requests", "input_tokens", "output_tokens"):
                    result[k] += usage[k]
                if usage.get("reasoning_tokens") is not None:
                    result["reasoning_tokens"] = (result.get("reasoning_tokens") or 0) + usage[
                        "reasoning_tokens"
                    ]
        result.update(
            **stats,
            search_provider=self.provider_id,
            lookup_status="requested" if "lookup" in plan or "lookup" in other else "phrase_only",
            verified_count=len(result.pop("verified")),
            number_checked=number is not None,
            number_accepted=bool(number and number["accepted"]),
        )
        if self.save_public_prior:
            links = {k: v for k, v in link_sources(hyp, text, docs).items() if k in eligible}
            if self.save_chapter_sources:
                from model.backends.chapter_sources import citation

                if any(archive_host(d["site"]) for d in links.values()):
                    result["chapter"]["stems"] = []
                result["public_prior"] = citation(docs, links, result.pop("fallback_title"))
            else:
                result["public_prior"] = passages(docs, links)
        return result
