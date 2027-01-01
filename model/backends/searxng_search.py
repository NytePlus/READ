"""Local SearXNG JSON API for already validated public terms. No system credentials."""

from __future__ import annotations

import re

from model.backends.live_search import public_hits

SEARCH_ID = "searxng-682cdd763-public-v1"


def routes(scope, query):
    library = scope in {"edition", "term"}
    source = scope.startswith("source_")
    archive = library or scope.endswith("archive")
    if library:
        return ("bing", "mwmbl")
    if archive:
        return ("mwmbl", "bing") if source else ("bing", "wikisource")
    if re.search(r"[\u3400-\u9fff]", query):
        return ("bing", "360search") if source else ("360search", "bing")
    return ("brave", "bing") if source else ("bing", "brave")


def fetch(port, engine, query, archive, library):
    import httpx

    if not isinstance(port, int) or not 1024 <= port <= 65535:
        raise ValueError("Invalid loopback port")
    data = {
        "format": "json",
        "engines": engine,
        "q": query,
        "language": "zh-CN" if re.search(r"[\u3400-\u9fff]", query) else "en-US",
        "safesearch": "0",
    }
    try:
        r = httpx.post(f"http://127.0.0.1:{port}/search", data=data, timeout=32, trust_env=False)
        r.raise_for_status()
        obj = r.json()
        if not isinstance(obj, dict) or not isinstance(obj.get("results"), list):
            return [], "malformed"
    except (ValueError, httpx.HTTPError):
        return [], "transport_error"
    results = obj["results"]
    if any(not isinstance(h, dict) or h.get("engine") != engine for h in results):
        raise ValueError("Unexpected search source")
    rows = [
        dict(href=h.get("url", ""), title=h.get("title") or "", body=h.get("content") or "")
        for h in results[: 15 if library else 10]
    ]
    docs = public_hits(rows, archive=archive, library_mode=library)
    if docs:
        return docs, "ok"
    if obj.get("unresponsive_engines"):
        return [], "upstream_error"
    return [], "empty"


def lookup(port, scope, value):
    """One engine per attempt. Retry an empty or failed search only once, as in Dev."""
    if scope not in {"edition", "term", "general", "phrase", "archive", "source_archive", "source_general"}:
        raise ValueError("Unknown search scope")
    if not re.fullmatch(r"""[\w ."'-]{2,84}""", value) or len(value.split()) > 6:
        raise ValueError("Expected a short public query")
    library = scope in {"edition", "term"}
    archive = library or scope.endswith("archive")
    attempts = []
    for i, engine in enumerate(routes(scope, value)):
        query = value
        if archive:
            suffix = (
                "site:gutenberg.org"
                if library or (scope == "source_archive" and i == 0)
                else "(site:gutenberg.org OR site:wikisource.org)"
            )
            query = f"{query} {suffix}"
        hits, state = fetch(port, engine, query, archive, library)
        attempts.append(dict(engine=engine, status=state))
        if hits:
            return hits, "ok", attempts
    status = "error" if all(a["status"] != "empty" for a in attempts) else "empty"
    return [], status, attempts
