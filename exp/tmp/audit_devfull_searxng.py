# 实验目的：在离线部署的 SearXNG 客户端用相同的公开测试查询比较各个搜索源。
# SearXNG   | Tested | General 3/3 | Site match | Selected
# 682cdd763 |   9    |      5      |      2     |    5
"""Query the local SearXNG JSON API. Never use a third-party public instance."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx

PROBES = [
    ("solar eclipse", ["solar", "eclipse"]),
    ("William Shakespeare", ["shakespeare"]),
    ("Pride and Prejudice", ["pride", "prejudice"]),
    ("Pride and Prejudice site:gutenberg.org", ["pride", "prejudice"]),
]


def lookup(port, engine, query):
    if not 1024 <= port <= 65535:
        raise ValueError("Unexpected service port")
    r = httpx.post(
        f"http://127.0.0.1:{port}/search",
        data={"format": "json", "q": query, "engines": engine, "language": "en-US", "safesearch": "0"},
        timeout=32,
        trust_env=False,
    )
    r.raise_for_status()
    obj = r.json()
    failed = obj.get("unresponsive_engines", [])
    if any(h.get("engine") != engine for h in obj["results"]):
        raise ValueError("Engine fallback not allowed")
    return obj["results"], failed


def test(pair):
    name, idx = pair
    query, terms = PROBES[idx]
    start = time.monotonic()
    try:
        hits, failed = lookup(args.port, name, query)
    except (ValueError, httpx.HTTPError, KeyError) as exc:
        hits, failed = [], [[name, type(exc).__name__]]
    sites = []
    for h in hits:
        url = urlsplit(h.get("url", ""))
        joined = " ".join((h.get("title") or "", h.get("content") or "")).lower()
        if not url.hostname or url.scheme not in {"https", "http"} or not h.get("title", "").strip():
            continue
        if not all(w in joined for w in terms):
            continue
        if idx == 3 and url.hostname not in {"www.gutenberg.org", "gutenberg.org"}:
            continue
        sites.append(url.hostname)
    return dict(
        at=datetime.now(timezone.utc).isoformat(),
        engine=name,
        probe=idx,
        seconds=round(time.monotonic() - start, 2),
        hits=len(hits),
        matched=len(sites),
        failed=failed,
        sites=list(dict.fromkeys(sites))[:3],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    args = p.parse_args()
    config = httpx.get(f"http://127.0.0.1:{args.port}/config", trust_env=False).json()
    engines = [a["name"] for a in config["engines"] if a.get("enabled")]
    with ThreadPoolExecutor(5) as pool:
        for idx in range(len(PROBES)):
            for row in pool.map(test, [(n, idx) for n in engines]):
                print(json.dumps(row), flush=True)
            time.sleep(2)
