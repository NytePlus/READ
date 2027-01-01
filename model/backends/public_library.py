"""Read a few short, public, cue-matched extracts from DDGS results, using Trafilatura."""

from __future__ import annotations

import re
from functools import lru_cache
from urllib.parse import urlsplit

ROOT = "https://www.gutenberg.org"
PATTERNS = (
    r"/ebooks/([1-9][0-9]{0,5})/?",
    r"/files/([1-9][0-9]{0,5})/\1-h/\1-h\.html?",
    r"/cache/epub/([1-9][0-9]{0,5})/pg\1(?:-images)?\.html?",
)


def book_url(link):
    """Allow only canonical Gutenberg book IDs on a fixed publisher endpoint."""
    try:
        url = urlsplit(link)
    except (TypeError, ValueError):
        return
    if url.scheme != "https" or url.netloc not in ("www.gutenberg.org", "gutenberg.org"):
        return
    for pattern in PATTERNS:
        if m := re.fullmatch(pattern, url.path):
            n = m[1]
            return f"{ROOT}/files/{n}/{n}-h/{n}-h.htm"


@lru_cache(maxsize=12)
def book_text(link):
    import httpx
    from trafilatura import extract

    url = book_url(link)
    if not url:
        raise ValueError("Only public Gutenberg books are supported")
    try:
        with httpx.stream("GET", url, timeout=16, follow_redirects=False) as response:
            if response.status_code != 200 or "html" not in response.headers.get("content-type", ""):
                return ""
            data = bytearray()
            for part in response.iter_bytes(65536):
                if len(data) + len(part) > 7_000_000:
                    return ""
                data.extend(part)
    except httpx.HTTPError:
        return ""
    return extract(bytes(data), fast=True, include_comments=False, include_tables=False) or ""


def fragments(text, prefixes):
    """Find a spelling in an independent passage. Never send the whole work."""
    prefixes = {p.lower() for p in prefixes if re.fullmatch("[a-z]{4}", p)}
    shortlist, seen = [], set()
    if not prefixes:
        return []
    initials = {p[:3] for p in prefixes}
    for m in re.finditer(r"\b[A-Z][a-z]{3,25}\b", text):
        token = m[0].lower()
        if token[:3] not in initials:
            continue
        start = max(0, m.start() - 85)
        sample = " ".join(text[start : m.end() + 96].split())
        if sample in seen:
            continue
        seen.add(sample)
        shortlist.append((int(token[:4] in prefixes), token, sample))
    count = {}
    for _, t, _ in shortlist:
        count[t] = count.get(t, 0) + 1
    ordered = sorted(shortlist, key=lambda v: (v[0], min(6, count[v[1]])), reverse=True)
    result = []
    for _ in range(3):
        seen = set()
        for _, token, excerpt in ordered:
            if token in seen or excerpt in result:
                continue
            result.append(excerpt)
            seen.add(token)
            if len(result) >= 12:
                return result
    return result


def requested_books(hits, prefixes, limit=10):
    if not prefixes:
        return []
    urls = list(dict.fromkeys(u for hit in hits if (u := book_url(hit.get("url", "")))))
    return urls[:limit]


def chapter_text(link):
    """Fetch UTF-8 text only from a fixed public book endpoint, never forward cue text."""
    import httpx

    url = book_url(link)
    if not url:
        raise ValueError("Expected an approved public book")
    num = url.split("/")[-3]
    endpoint = f"{ROOT}/cache/epub/{num}/pg{num}.txt"
    data = bytearray()
    try:
        with httpx.stream("GET", endpoint, timeout=20, follow_redirects=False) as r:
            if r.status_code != 200 or "text/plain" not in r.headers.get("content-type", ""):
                return ""
            for block in r.iter_bytes(65536):
                if len(data) + len(block) > 7_000_000:
                    break
                data.extend(block)
    except httpx.HTTPError:
        return ""
    return data.decode("utf-8-sig", errors="replace")


def chapter_fragments(text, keys):
    """Apply the same per-key extraction to many requests for a single public book."""
    samples = []
    for key in keys:
        samples.extend(fragments(text, [key]))
    return list(dict.fromkeys(samples))


def plain_chapter(link, keys):
    """Fetch and filter one approved chapter request."""
    if not book_url(link) or not keys or len(keys) > 4 or not all(re.fullmatch("[a-z]{4}", key) for key in keys):
        raise ValueError("Expected an approved public book and bounded cue prefixes")
    return chapter_fragments(chapter_text(link), keys)
