"""Public search adapter. DDGS owns network search, engine selection and ranking."""

from __future__ import annotations

from urllib.parse import urlsplit

LIBRARIES = ("gutenberg.org", "wikisource.org")
SEARCH_ID = "ddgs-9.16.3-public-v2"
PASSES = {"r1": "yahoo", "fallback": "auto"}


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
    if archive:
        query = f"{query} (site:gutenberg.org OR site:wikisource.org)"
    try:
        rows = DDGS(timeout=12).text(
            query, region="us-en", backend=backend, max_results=10
        )
    except DDGSException as exc:
        if str(exc) == "No results found.":
            return []
        raise OSError("DDGS lookup failed") from None
    return public_hits(rows, archive=archive)


def public_hits(rows, *, archive):
    """Apply the same URL, host, field size and hit limits to either engine."""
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
        if len(results) == 5:
            break
    return results


def search_web(query: str, *, archive: bool = False) -> list[dict]:
    """Retry the same query on another backend once if the first lookup is empty."""
    try:
        hits = search_once(query, archive=archive)
    except OSError:
        hits = []
    return hits or search_once(query, archive=archive, stage="fallback")
