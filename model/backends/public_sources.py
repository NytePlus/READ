"""Optional source identification with the same DDGS and public-library operators on both clients."""

from __future__ import annotations

import re
from model.backends.live_search import archive_host
from model.backends.public_library import book_url, requested_books
from model.backends.spelling import evidence, link_sources, phrase_query, tokens
from model.backends.web_search import public_query_text

SOURCE_CHECK = "先辨出处，用英文书名和独特人物或事件检索核实近音错词，只输出当前句。"


def source_query(hyp, draft, plan, source_plan):
    query = source_plan.get("lookup", {}).get("query", "")
    if not query:
        query = plan.get("lookup", {}).get("query", "") or phrase_query(hyp, draft)
    if query:
        public_query_text(query.replace('"', ""), hyp)
    return query


def prefixes(plan, source_plan):
    stems = set()
    for item in (plan, source_plan):
        for t in tokens(item.get("lookup", {}).get("cue", "")):
            if t.isalpha() and 5 <= len(t) <= 24:
                stems.add(t[:4])
    return sorted(stems)[:4]


def ranked_sources(hyp, draft, history, base, extra, stems, read_fragments, *, precise=True):
    """Compare documents for one utterance only. Prefer published spellings to unrelated names."""
    streams = (
        extra.get("archive", []),
        base.get("archive", []),
        base.get("phrase", []),
        extra.get("general", []),
        base.get("general", []),
    )
    hits = [h for s in streams for h in s]
    available = requested_books(hits, stems)
    examples = []
    seen = set()
    for h in hits:
        url = book_url(h.get("url", ""))
        if url not in available or url in seen:
            continue
        seen.add(url)
        samples = read_fragments(url, stems)
        for fragment in samples[:12]:
            examples.append(dict(site="www.gutenberg.org", title=h["title"], url=url, snippet=fragment))
    library = [h for h in hits if archive_host(h["site"])]
    if precise:
        # Rank complete short passages after screening each one. A long document may
        # discuss many similar names. A high-scoring unrelated sentence must not
        # suppress the only spelling match before the shortlist is constructed.
        passages = []
        for doc in examples:
            for part in re.split(r"(?:\.\.\.|[.!?]\s+|\n)", doc["snippet"]):
                if part.strip():
                    passages.append(dict(doc, snippet=part.strip()))
        linked = []
        for doc in library + passages:
            screened = evidence(hyp, draft, history, [doc])
            if link_sources(hyp, draft, screened):
                linked.extend(screened)
        if linked:
            return evidence(hyp, draft, history, linked)
    trusted = evidence(hyp, draft, history, library + examples)
    if link_sources(hyp, draft, trusted):
        return trusted
    return evidence(hyp, draft, history, hits + examples)


def grounded_cues(hyp, draft, plan, documents, *, precise=True):
    """Restrict edits to the planned cue, a changed spelling or a proper name in a title."""
    from model.backends.spelling import near_names

    cues = set(tokens(plan.get("lookup", {}).get("cue", "")))
    proposed = set(tokens(draft)) - set(tokens(hyp))
    keep = set()
    for old, name, doc in near_names(hyp, draft, documents):
        title = set(tokens(re.sub(r"['’]s\b", "", doc["title"])))
        studied = old in cues and (not precise or len(cues) == 1)
        titled = name in title and (not precise or archive_host(doc["site"]))
        if studied or titled or name in proposed:
            keep.add(old)
    return keep


def close_passages(hyp, draft, docs):
    """Drop a four-word excerpt if any three aligned words already occur in an input window.

    Keep an independently retrieved book title when its snippet is too close.
    Never inspect a reference or a term list when applying this test.
    """
    from model.backends.spelling import grams

    def masks(text):
        return {(j, seq[:j] + seq[j + 1 :]) for seq in grams(text) for j in range(4)}

    blocked = masks(hyp) | masks(draft)
    result = []
    seen = set()
    for doc in docs:
        title = doc["title"]
        if blocked & masks(title):
            continue
        if blocked & masks(title + " " + doc["snippet"]):
            doc = dict(doc, snippet="")
        key = (doc["title"].casefold(), doc["snippet"].casefold())
        if key not in seen:
            result.append(doc)
            seen.add(key)
    return result
