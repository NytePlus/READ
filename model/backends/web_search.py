"""A single bounded public search tool. No credentials, redirects or page fetching."""

from __future__ import annotations

import http.client
import json
import re
import ssl
from urllib.parse import urlencode, urlsplit
from xml.etree import ElementTree

TOOL = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": (
            "Look up the spelling of a suspicious recent public name or term. "
            "Only search when there is evidence of freshness. Use up to six public keywords in query, no private data."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": 80},
                "time_cue": {
                    "type": "string",
                    "maxLength": 64,
                    "description": "Exact short phrase from the input indicating a recent or changing event. Do not call for static names, history or ordinary speech.",
                },
            },
            "required": ["query", "time_cue"],
            "additionalProperties": False,
        },
    },
}


def public_query(call: dict, hyp: str) -> str:
    """Validate the model's arguments before any request leaves the application."""
    if call["type"] != "function" or call["function"]["name"] != "search_web":
        raise ValueError("Unexpected tool")
    args = json.loads(call["function"]["arguments"])
    if (
        not isinstance(args, dict)
        or args.keys() != {"query", "time_cue"}
        or not isinstance(args["query"], str)
    ):
        raise ValueError("Invalid search arguments")
    # The search provider sees only the separate short query, never the tool arguments object.
    cue = args["time_cue"]
    if not isinstance(cue, str) or not 1 <= len(cue.strip()) <= 64 or cue.casefold() not in hyp.casefold():
        raise ValueError("Missing freshness cue")
    query = " ".join(args["query"].split())
    if (
        not re.fullmatch(r"[\w .'-]{2,80}", query)
        or len(query.split()) > 6
        or any(len(term) > 24 for term in query.split())
        or re.search(r"\d{7}|(?:^| )sk-|[\w-]\.[a-zA-Z]{2,}\b", query, re.I)
        or len(re.findall(r"[\u3400-\u9fff]", query)) > 20
        or " ".join(hyp.split()).strip(" .!?。！？").casefold() in query.casefold()
    ):
        raise ValueError("Query outside the public keyword policy")
    return query


def search_web(query: str) -> list[dict]:
    """Return at most five short, untrusted snippets. Never request a result URL."""
    conn = http.client.HTTPSConnection("cn.bing.com", timeout=22, context=ssl.create_default_context())
    try:
        conn.request(
            "GET",
            "/search?" + urlencode({"format": "rss", "q": query}),
            headers={"User-Agent": "READ-ASR/0.1 (research; https://github.com/NytePlus/READ)"},
        )
        response = conn.getresponse()
        if response.status != 200:
            return []
        raw = response.read(100_001)
    finally:
        conn.close()
    if len(raw) > 100_000 or b"<!DOCTYPE" in raw.upper() or b"\x00" in raw:
        return []
    try:
        items = ElementTree.fromstring(raw).findall("./channel/item")
    except ElementTree.ParseError:
        return []
    results = []
    for item in items[:5]:
        url = urlsplit(item.findtext("link", ""))
        if url.scheme not in {"http", "https"} or not url.hostname:
            continue
        title = item.findtext("title", "").strip()[:160]
        if title:
            results.append(
                dict(
                    site=url.hostname[:100],
                    title=title,
                    date=item.findtext("pubDate", "").strip()[:48],
                    snippet=item.findtext("description", "").strip()[:360],
                )
            )
    return results
