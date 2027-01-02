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


def phrase_query(hyp: str, draft: str) -> str:
    """Two stable disjoint bigrams. Only for explicitly public English audio."""
    words = tokens(hyp)
    if len(words) < 6:
        return ""
    other = " " + " ".join(tokens(draft)) + " "
    pairs = [
        (len(a) * len(b), i, a + " " + b)
        for i, (a, b) in enumerate(zip(words, words[1:]))
        if f" {a} {b} " in other
    ]
    if not pairs:
        return ""
    _, j, phrase = max(pairs)
    _, _, extra = max((p for p in pairs if abs(p[1] - j) > 1 and p[2] != phrase), default=(0, -1, ""))
    return f'"{phrase}" {extra}'.strip()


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


def near_names(hyp, draft, docs):
    """Keep only public spellings close to an input token, discounting possessives."""

    def stems(text):
        return tokens(re.sub(r"['’]s\b", "", text))

    raw, direct = set(stems(hyp)), set(stems(draft))
    words = {w for w in raw if len(w) >= 5}
    seen = set()
    for doc in docs:
        for field in ("title", "snippet"):
            line = re.sub(r"['’]s\b", "", doc[field])
            for match in re.finditer(r"\b[A-Z][a-zA-Z]{3,}\b", line):
                name = match[0].lower()
                if name in raw or name in seen:
                    continue
                score, old = max(((similar(t, name), t) for t in words), default=(0.0, ""))
                if not old or not (old[-1] == name[-1] or name == old + "e" or name in direct):
                    continue
                if old == name + "s" or name == old + "s" and name not in direct:
                    continue
                if score >= 0.80 and (name in direct or field == "title" or score >= 0.84):
                    seen.add(name)
                    yield old, name, doc


def focus(hyp, draft, docs):
    """Prefer the closest attested alternative per surface form; return citations, never options."""
    links = {}
    for old, name, doc in near_names(hyp, draft, docs):
        weight = similar(old, name)
        if old not in links or weight > links[old][0]:
            links[old] = (weight, doc)
    result = []
    for _, doc in links.values():
        if doc not in result:
            result.append(doc)
    return result[:RANKED_DOCUMENT_LIMIT]


def link_sources(hyp, draft, docs):
    """Associate each ambiguous ASR spelling with at most one document, without answers."""
    links = {}
    for old, name, doc in near_names(hyp, draft, docs):
        if old.startswith(name) and len(old) > len(name) + 1:
            continue
        weight = similar(old, name)
        if old not in links or weight > links[old][0]:
            links[old] = (weight, doc)
    return {old: doc for old, (_, doc) in links.items()}


def authorized_edits(hyp, draft, links, mapping):
    """Accept only model-written spellings that occur in the associated source."""
    if not isinstance(mapping, dict):
        return {}
    accepted = {}
    for key, word in mapping.items():
        if not isinstance(word, str) or not re.fullmatch("[A-Za-z]{3,32}", word):
            continue
        old = key.casefold()
        if old not in links or old == word.lower():
            continue
        names = near_names(hyp, draft, [links[old]])
        if any((token, name) == (old, word.lower()) for token, name, _ in names):
            accepted[old] = word
    return accepted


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
