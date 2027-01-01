"""Public search adapter. DDGS owns network search, engine selection and ranking."""

from __future__ import annotations

from urllib.parse import urlsplit

LIBRARIES = ("gutenberg.org", "wikisource.org")
SEARCH_ID = "ddgs-9.16.3-public-v2"
PASSES = {
    "r1": "yahoo",
    "fallback": "auto",
    "title": "auto",
    "titlefallback": "yahoo",
    "edition": "yahoo",
    "altedition": "auto",
    "term": "yahoo",
    "altterm": "auto",
}


def archive_host(host: str) -> bool:
    return any(host == h or host.endswith("." + h) for h in LIBRARIES)


def search_once(query: str, *, archive: bool = False, stage: str = "r1") -> list[dict]:
    """Receive a validated public query. Do not send the transcript or API key."""
    try:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException
    except ImportError:
        raise RuntimeError("Install the optional dependencies in requirements-search.txt") from None
    backend = PASSES[stage]
    library_mode = stage in ("edition", "altedition", "term", "altterm")
    if archive:
        suffix = (
            "site:gutenberg.org"
            if stage == "title" or library_mode
            else "(site:gutenberg.org OR site:wikisource.org)"
        )
        query = f"{query} {suffix}"
    try:
        rows = DDGS(timeout=12).text(
            query, region="us-en", backend=backend, max_results=15 if library_mode else 10
        )
    except DDGSException as exc:
        if str(exc) == "No results found.":
            return []
        raise OSError("DDGS lookup failed") from None
    return public_hits(rows, archive=archive, library_mode=library_mode)


def public_hits(rows, *, archive, library_mode):
    """Apply the same URL, host, book, field size and hit limits to either engine."""
    results = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            link = urlsplit(row.get("href", ""))
            host = link.hostname
        except (TypeError, ValueError):
            continue
        if (
            link.scheme not in ("http", "https")
            or not host
            or link.username is not None
            or link.password is not None
        ):
            continue
        if archive and not archive_host(host):
            continue
        if library_mode:
            from model.backends.public_library import book_url

            if not book_url(link.geturl()):
                continue
        title = str(row.get("title") or "").strip()[:160]
        if title:
            results.append(
                dict(
                    site=host[:100],
                    title=title,
                    snippet=str(row.get("body") or "").strip()[:360],
                    url=link.geturl()[:512],
                )
            )
        if len(results) == (8 if library_mode else 5):
            break
    return results


def search_web(query: str, *, archive: bool = False, source: bool = False) -> list[dict]:
    """Use the alternate backend once, only on an empty or failed lookup."""
    first, retry = ("title", "titlefallback") if source else ("r1", "fallback")
    try:
        hits = search_once(query, archive=archive, stage=first)
    except OSError:
        hits = []
    return hits or search_once(query, archive=archive, stage=retry)


def edition_queries(query):
    """Reuse only checked, model-proposed public terms. Do not add names or answers."""
    names = [s for s in query.replace('"', "").split() if len(s) > 2 and s[0].isupper()]
    roles = [(query, "edition")]
    if names and 5 <= len(names[0]) <= 24:
        roles.append(('"' + names[0] + '"', "term"))
    return roles


def search_edition(query, scope):
    if scope not in ("edition", "term"):
        raise ValueError("Invalid publication query")
    try:
        hits = search_once(query, archive=True, stage=scope)
    except OSError:
        hits = []
    return hits or search_once(query, archive=True, stage="alt" + scope)
