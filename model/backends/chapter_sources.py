"""Match an earlier public edition to a new ASR cue without using candidate texts."""

import re

from model.backends.spelling import _BLOCK, grams, similar, tokens


def excerpt(hyp, entries):
    """Select one distinct near-name citation, never matching the current sentence."""
    raw = set(tokens(hyp))

    def masks(text):
        return {(j, s[:j] + s[j + 1 :]) for s in grams(text) for j in range(4)}

    blocked = masks(hyp)
    ranked = {}
    for row in entries:
        cues = [w for w in raw if len(w) >= 5 and w[:4] in row["stems"]]
        if not cues:
            continue
        for sample in row["fragments"]:
            for sentence in re.split(r"[.?!]\s+|\n", sample):
                s = sentence.strip()
                if not s or _BLOCK.search(s) or blocked & masks(s):
                    continue
                for name in re.findall(r"\b[A-Z][a-z]{3,25}\b", s):
                    term = name.lower()
                    if term in raw:
                        continue
                    match = max((similar(w, term) for w in cues if w[-1] == term[-1]), default=0)
                    if match >= 0.84:
                        key = (s, row["url"])
                        ranked[key] = max(ranked.get(key, ()), (match, len(set(tokens(s)) & raw)))
    return max(ranked, key=ranked.get) if ranked else ("", "")


def matched_title(hyp, draft, plans, hits):
    """Use a matching book title when excerpt ranking returned non-library sites only."""
    from model.backends.public_library import book_url
    from model.backends.public_sources import close_passages

    def names(p):
        return {s.casefold() for s in re.findall(r"\b[A-Z][a-z]{4,}\b", p.get("lookup", {}).get("query", ""))}

    anchors = names(plans[0]) & names(plans[1])
    if not anchors:
        return ""
    for hit in hits:
        title = hit["title"].strip()
        if not book_url(hit.get("url", "")) or not anchors.intersection(tokens(title)):
            continue
        if re.search(r"^index\b|^books (?:by|about)\b|[^\x00-\x7F]{5}", title, re.I) or _BLOCK.search(title):
            continue
        if close_passages(hyp, draft, [dict(title=title, snippet="")]):
            return title
    return ""


def citation(docs, links, fallback=""):
    """Prefer filtered linked documents, then a book passage or matching publication."""
    from model.backends.grounded_postedit import passages
    from model.backends.live_search import archive_host

    primary = list(links.values()) or [d for d in docs if archive_host(d["site"])]
    return passages(primary, {}) if primary else fallback or passages(docs, {})
