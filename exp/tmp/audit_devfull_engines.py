# 实验目的：逐个测试已安装 DDGS 的实际文本后端，区分连接成功、有效结果与书籍站点支持。
# DDGS      | Enabled | HTTP success | Matched general | Matched site
# 9.16.3    |    5    |       3      |          2      |       0
"""Live backend check. Queries contain only generic public facts and publications."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from urllib.parse import urlsplit

from ddgs.ddgs import DDGS
from ddgs.engines import ENGINES
from ddgs.http_client import HttpClient


PROBES = [
    ("solar eclipse", ["solar", "eclipse"]),
    ("William Shakespeare", ["shakespeare"]),
    ("Pride and Prejudice", ["pride", "prejudice"]),
    ("Pride and Prejudice site:gutenberg.org", ["pride", "prejudice"]),
]
STATS = {}
REQUEST = HttpClient.request
CHALLENGE = re.compile(
    r"verify (?:that )?you are (?:a )?human|security challenge|unusual traffic|are you a robot|<title>[^<]*(?:captcha|access denied|blocked)|captcha[-_ ]form|cf-chl-|/sp/captcha|anomaly-modal__title",
    re.I,
)


def observed(*args, **kwargs):
    url = kwargs.get("url", "") or next(
        (a for a in args if isinstance(a, str) and a.startswith("https://")), ""
    )
    host = urlsplit(url).hostname or "other"
    try:
        r = REQUEST(*args, **kwargs)
        meta = dict(code=r.status_code, bytes=len(r.content), blocked=bool(CHALLENGE.search(r.text)))
        if r.status_code == 200 and r.text.strip().startswith(("[", "{")):
            try:
                obj = json.loads(r.text)
                meta["api"] = type(obj).__name__
                meta["items"] = len(obj[1]) if isinstance(obj, list) and len(obj) > 1 else len(obj)
            except (ValueError, TypeError):
                pass
    except Exception as exc:
        detail = str(exc).casefold()
        reason = next(
            (
                v
                for v in ("eof", "timed out", "connection reset", "timeout", "tls", "403", "429")
                if v in detail
            ),
            "failure",
        )
        meta = dict(code=reason, error=type(exc.__cause__ or exc).__name__)
        raise
    finally:
        STATS.setdefault(host, []).append(meta)
    return r


def test(pair):
    key, idx = pair
    query, terms = PROBES[idx]
    client = DDGS(timeout=12)
    engines = client._get_engines("text", key)
    assert [e.name for e in engines] == [key]
    hostname = urlsplit(engines[0].search_url.replace("{lang}", "en")).hostname
    start = time.monotonic()
    offset = len(STATS.get(hostname, []))
    failure = ""
    try:
        hits = client.text(query, backend=key, region="us-en", max_results=10)
    except Exception as exc:
        failure = "empty" if str(exc) == "No results found." else type(exc).__name__
        hits = []
    valid = []
    for h in hits:
        url = urlsplit(h.get("href", ""))
        if not url.hostname or url.scheme not in {"http", "https"} or not h.get("title", "").strip():
            continue
        if not all(token in (h["title"] + " " + h.get("body", "")).lower() for token in terms):
            continue
        if idx == 3 and url.hostname not in {"gutenberg.org", "www.gutenberg.org"}:
            continue
        valid.append(url.hostname)
    return dict(
        at=datetime.now(timezone.utc).isoformat(),
        version=version("ddgs"),
        engine=key,
        probe=idx,
        seconds=round(time.monotonic() - start, 2),
        http=STATS.get(hostname, [])[offset:],
        hits=len(hits),
        matched=len(valid),
        error=failure,
        sites=list(dict.fromkeys(valid))[:3],
    )


if __name__ == "__main__":
    HttpClient.request = observed
    try:
        with ThreadPoolExecutor(5) as pool:
            for idx in range(len(PROBES)):
                for record in pool.map(test, [(k, idx) for k in sorted(ENGINES["text"])]):
                    print(json.dumps(record), flush=True)
                time.sleep(2)
    finally:
        HttpClient.request = REQUEST
