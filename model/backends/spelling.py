"""Evidence retrieval over vetted public search results, without labels or ASR options."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

# Per-query limits apply before merging. This bound applies to the ranked, deduplicated pool.
RANKED_DOCUMENT_LIMIT = 10

_WORD = re.compile(r"[a-z]+(?:['-][a-z]+)*")
_BLOCK = re.compile(
    r"librispeech|test[-_ ](other|clean)|\.jsonl|spgi-val|asr dataset|huggingface|openslr|"
    r"kaggle|librilight|\d{3,5}-\d{4,8}-\d{4}|automatic speech recognition|speech corpus",
    re.I,
)


def tokens(text):
    return _WORD.findall(text.lower().replace("’", "'"))


def grams(text, n=4):
    w = tokens(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def similar(a: str, b: str) -> float:
    if min(len(a), len(b)) < 4 or abs(len(a) - len(b)) > 3 or a[0] != b[0]:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def evidence(hyp, draft, history, hits):
    """Rank unique citations and remove overlapping utterance fragments."""
    # Score the spelling of proper names independently of the possessive suffix.
    original = set(tokens(re.sub(r"['’]s\b", "", hyp)))
    fixed = set(tokens(re.sub(r"[\x27’]s\b", "", draft)))
    derived = fixed - original
    distinctive = {x for x in tokens(history) if len(x) >= 6}
    words = original | fixed
    hidden = grams(hyp) | grams(draft)
    nearby = {x for x in words if len(x) >= 5}
    used = set()
    ranked = []

    def relevance(text):
        normalized = re.sub(r"['’]s\b", "", text)
        bag = set(tokens(normalized))
        names = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z]{3,}\b", normalized)}
        # Prefer a competing spelling in a title or name over incidental overlap.
        support = max((similar(a, b) for a in nearby for b in names - words), default=0)
        changes = {w for w in derived if len(w) >= 4}
        return (
            12 * len(bag & changes)
            + 14 * (support if support >= 0.72 else 0)
            + min(3, len(bag & nearby))
            + min(3, len(bag & distinctive))
        )

    for h in hits:
        if _BLOCK.search(" ".join(str(x) for x in h.values())):
            continue
        title = h["title"][:160].strip()
        if not title or hidden & grams(title):
            continue
        chunks = re.split(r"(?:\.\.\.|[.!?]\s+|\n)", h.get("snippet", ""))
        chunks = [c.strip()[:360] for c in chunks if c.strip() and not hidden & grams(c)]
        best = max(chunks, key=relevance, default="")
        score = relevance(title) + relevance(best)
        if score > 0 and not (hidden & grams(title + " " + best)):
            ranked.append((score, dict(site=h["site"], title=title, snippet=best, url=h.get("url", ""))))
    result = []
    for score, doc in sorted(ranked, key=lambda pair: -pair[0]):
        key = (doc["title"].casefold(), doc["snippet"].casefold())
        if key in used:
            continue
        used.add(key)
        result.append(doc)
        if len(result) == RANKED_DOCUMENT_LIMIT:
            break
    return result


def close_passages(hyp, draft, docs):
    """Drop a four-word excerpt if any three aligned words already occur in an input window.

    Keep an independently retrieved book title when its snippet is too close.
    Never inspect a reference or a term list when applying this test.
    """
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


def cited_edits(hyp, sources, proposal):
    """After inference, require literal words in the ASR and any citation. No similarity gate."""
    words = {w.lower() for w in re.findall("[a-zA-Z]+", hyp)}
    cited = {
        w.lower()
        for doc in sources
        for key in ("title", "snippet")
        for w in re.findall("[a-zA-Z]+", doc[key])
    }
    return {
        old.lower(): word
        for old, word in proposal.items()
        if old.lower() in words and word.lower() in cited and old.lower() != word.lower()
    }


def apply_edits(hyp, draft, changes):
    """Project confirmed substitutions onto the aligned draft, preserving possessive suffixes."""
    if not changes:
        return draft
    words = re.compile(r"[A-Za-z]+")
    source = list(words.finditer(hyp))
    dest = list(words.finditer(draft))
    keys = [w[0].lower() for w in source]
    drafts = [w[0].lower() for w in dest]
    edits = []
    for tag, i, j, k, end in SequenceMatcher(None, keys, drafts, autojunk=False).get_opcodes():
        if tag in ("equal", "replace") and j - i == end - k:
            for n in range(i, j):
                if keys[n] in changes:
                    m = dest[k + n - i]
                    edits.append((m.start(), m.end(), changes[keys[n]]))
        elif tag == "insert" and i and end - k == 1 and keys[i - 1] in changes:
            # Keep the spoken wording immediately after a verified spelling.
            edits.append((dest[k - 1].end(), dest[end - 1].end(), ""))
    for start, end, word in reversed(edits):
        draft = draft[:start] + word + draft[end:]
    return draft
