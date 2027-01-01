# 实验目的：按冻结的 Dev 检索顺序调用 SearXNG 或 DDGS 与 Trafilatura，仅处理经许可的公开短查询和书号。
# Same first queries | Distinct | Nonempty | Terminal errors | Gutenberg
# SearXNG            |      117 |       86 |               0 |         0
# DDGS               |      117 |      111 |               0 |        47
"""Run this on the internet client. No ASR corpus, API credentials, or scoring files."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import re
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from model.backends.live_search import SEARCH_ID as DDGS_ID, search_edition, search_web
from model.backends.public_library import (
    book_text,
    book_url,
    chapter_text,
    chapter_fragments,
    fragments,
    requested_books,
)


PORT = None
SEARCH_ID = DDGS_ID


def configure(port):
    global PORT, SEARCH_ID
    if port:
        from model.backends.searxng_search import SEARCH_ID as searx_id

        PORT, SEARCH_ID = port, searx_id
    else:
        PORT, SEARCH_ID = None, DDGS_ID


def digest(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def validate(job):
    if set(job) not in ({"calls", "stems"}, {"url", "stems"}):
        raise ValueError("Unknown projection")
    if len(job["stems"]) > 4 or any(not re.fullmatch("[a-z]{4}", s) for s in job["stems"]):
        raise ValueError("Invalid cue")
    if "url" in job:
        if not job["url"] or book_url(job["url"]) != job["url"]:
            raise ValueError("Invalid publication")
        return
    roles = set()
    for scope, query in job["calls"]:
        if scope not in {
            "archive",
            "general",
            "phrase",
            "source_archive",
            "source_general",
            "edition",
            "term",
        }:
            raise ValueError("Unexpected scope")
        if not re.fullmatch(r"""[\w ."'-]{2,84}""", query) or len(query.split()) > 6 or scope in roles:
            raise ValueError("Unexpected public search")
        if re.search(r"\d{5}|(?:^| )sk-|\b(?:password|secret|token|api[-_ ]?key)\b", query, re.I):
            raise ValueError("Not public")
        roles.add(scope)


active = 0
peak = 0
starts_per_second = 0.0
next_start = 0.0
pace_lock = Lock()


def search(job):
    global active, peak, next_start
    if starts_per_second:
        with pace_lock:
            time.sleep(max(0.0, next_start - time.monotonic()))
            next_start = time.monotonic() + 1.0 / starts_per_second
    with lock:
        active += 1
        peak = max(peak, active)
    try:
        return lookup_once(job)
    finally:
        with lock:
            active -= 1


def lookup_once(job):
    scope, q = job
    begin = stamp()
    if PORT:
        from model.backends.searxng_search import lookup

        hits, status, attempts = lookup(PORT, scope, q)
        time.sleep(0.35)
        return dict(status=status, at=begin, hits=hits, attempts=attempts)
    try:
        if scope in {"edition", "term"}:
            hits = search_edition(q, scope)
        else:
            hits = search_web(q, archive=scope.endswith("archive"), source=scope.startswith("source_"))
        status = "ok" if hits else "empty"
    except OSError:
        hits, status = [], "error"
    time.sleep(0.35)
    return dict(status=status, at=begin, hits=hits)


lock = Lock()
last = 0.0


def publication(job):
    global last
    kind, url, stems = job
    with lock:
        time.sleep(max(0, last + 1 - time.monotonic()))
        last = time.monotonic()
    when = stamp()
    if kind == "chapters":
        text = chapter_text(url)
        # Each prefix is independent in plain_chapter. Fetch once per URL and
        # combine extracts in the original order without sharing cues across rows.
        separate = {p: chapter_fragments(text, [p]) for p in sorted({p for keys in stems for p in keys})}
        extracts = {",".join(k): list(dict.fromkeys(t for p in k for t in separate[p])) for k in stems}
    else:
        text = book_text(url)
        extracts = {",".join(k): fragments(text, list(k)) for k in stems}
    return dict(at=when, chars=len(text), fragments=extracts)


def load(db, key):
    r = db.execute("select result from requests where k=?", (digest(key),)).fetchone()
    return json.loads(r[0]) if r else None


def put(db, key, result):
    data = json.dumps(result, ensure_ascii=False)
    k = digest(key)
    if load(db, key) is None:
        db.execute("insert into requests values(?,?)", (k, data))
    else:
        db.execute("create table if not exists attempts(k text, result text)")
        db.execute("insert into attempts select k,result from requests where k=?", (k,))
        cur = db.execute(
            "update requests set result=? where k=? and json_extract(result,'$.status')='error'", (data, k)
        )
        if cur.rowcount != 1:
            raise ValueError("Only transport failures may be retried")
    db.commit()


def query_batch(db, calls, workers, accept_errors):
    """Only retry transport failures. Do not retry genuine empty searches or change providers."""

    def pending():
        return [j for j in calls if (load(db, j) or {}).get("status", "error") == "error"]

    todo = pending()
    print(stamp(), "search new or failed", len(todo), "unique", len(calls), flush=True)
    start = time.monotonic()
    attempt = 0
    pauses = 0
    while todo:
        cooldown = False
        failed = []
        counts = Counter()
        size = workers
        with ThreadPoolExecutor(size) as pool:
            # Short queues limit network activity during outages.
            for a in range(0, len(todo), size * 3):
                group = todo[a : a + size * 3]
                tasks = {pool.submit(search, j): j for j in group}
                interrupted = 0
                for task in as_completed(tasks):
                    j = tasks[task]
                    record = task.result()
                    put(db, j, record)
                    counts[record["status"]] += 1
                    if record["status"] == "error":
                        failed.append(j)
                        interrupted += 1
                print(
                    stamp(),
                    "attempt",
                    attempt + 1,
                    sum(counts.values()),
                    len(todo),
                    dict(counts),
                    "elapsed",
                    round(time.monotonic() - start, 2),
                    "peak",
                    peak,
                    flush=True,
                )
                if interrupted >= max(4, len(group) // 3):
                    cooldown = True
                    pauses += 1
                    if pauses > 5:
                        raise ConnectionError("Search service unavailable. Partial cache saved.")
                    todo = failed + todo[a + len(group) :]
                    break
        if cooldown:
            delay = min(600, 60 * 2 ** (pauses - 1))
            print(stamp(), "backoff", delay, "remaining", len(todo), flush=True)
            time.sleep(delay)
            continue
        todo = failed
        if todo:
            if attempt >= 2:
                if accept_errors:
                    return
                raise ConnectionError("Search failed after backoff. Partial cache saved.")
            time.sleep((30, 120)[attempt])
            attempt += 1


def publish_books(db, jobs):
    missing = [j for j in jobs if load(db, j) is None]
    counts = Counter()
    print(stamp(), "publication", "new", len(missing), "unique", len(jobs), flush=True)
    started = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        tasks = {pool.submit(publication, j): j for j in missing}
        for i, task in enumerate(as_completed(tasks), 1):
            j = tasks[task]
            record = task.result()
            channel = "chapter" if j[0] == "chapters" else "book"
            for stems in j[2]:
                entry = dict(record, fragments=record["fragments"][",".join(stems)])
                put(db, [channel, j[1], stems], entry)
                counts["match"] += bool(entry["fragments"])
            put(db, j, dict(at=record["at"]))
            if i % 50 == 0 or i == len(missing):
                print(
                    stamp(),
                    "publication",
                    i,
                    len(missing),
                    dict(counts),
                    "elapsed",
                    round(time.monotonic() - started, 2),
                    "peak",
                    peak,
                    flush=True,
                )


def urls(job, db):
    stems = job["stems"]
    calls = dict(job["calls"])
    stream = []
    for role in ("source_archive", "archive", "phrase", "source_general", "general", "edition", "term"):
        if role in calls:
            stream.extend(load(db, [role, calls[role]])["hits"])
    return requested_books(stream, stems)


def batch(path, workers, database, search_only=False, accept_errors=False):
    with sqlite3.connect(database, timeout=60) as db:
        db.execute("create table if not exists requests (k text primary key, result text not null)")
        process(path, db, workers, search_only, accept_errors)


def process(path, db, workers, search_only, accept_errors):
    dest = path.with_suffix(".ans.gz")
    with path.open() as f:
        jobs = {digest(v): v for v in map(json.loads, f)}
    print(stamp(), path.name, len(jobs), "groups")
    for v in jobs.values():
        validate(v)
    if dest.exists():
        with gzip.open(dest, "rt") as f:
            keys = []
            for r in map(json.loads, f):
                if r.get("provider") != SEARCH_ID:
                    raise ValueError("Wrong search provider")
                keys.append(r["key"])
        if keys != list(jobs):
            raise ValueError("Wrong resume file")
        return
    calls = dict.fromkeys(tuple(x) for v in jobs.values() for x in v.get("calls", []))
    if calls:
        with open("queries.lock", "a") as search_lock:
            fcntl.flock(search_lock, fcntl.LOCK_EX)
            query_batch(db, calls, workers, accept_errors)
    if search_only:
        return
    with open("publications.lock", "a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        publish(jobs, db, dest)


def publish(jobs, db, dest):
    sets = {}
    extra = {}
    for v in jobs.values():
        stems = tuple(v["stems"])
        if "url" in v:
            if not load(db, ["chapter", v["url"], stems]):
                extra.setdefault(v["url"], set()).add(stems)
        else:
            for url in urls(v, db):
                if not load(db, ["book", url, stems]):
                    sets.setdefault(url, set()).add(stems)
    books = [("bulk", url, tuple(sorted(keys))) for url, keys in sets.items()]
    books.extend(("chapters", url, tuple(sorted(keys))) for url, keys in extra.items())
    publish_books(db, books)
    tmp = dest.with_suffix(".partial")
    with gzip.open(tmp, "wt", compresslevel=5) as out:
        for k, v in jobs.items():
            if "url" in v:
                result = load(db, ["chapter", v["url"], v["stems"]])
            else:
                results = {s: load(db, [s, q]) for s, q in v["calls"]}
                books = {url: load(db, ["book", url, v["stems"]]) for url in urls(v, db)}
                result = dict(results=results, books=books)
            out.write(json.dumps(dict(key=k, provider=SEARCH_ID, **result), ensure_ascii=False) + "\n")
    tmp.replace(dest)
    print(stamp(), "complete", dest.name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("jobs", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=16, choices=range(1, 17))
    p.add_argument(
        "--max-starts",
        type=int,
        choices=range(1, 17),
        help="Query starts per second (full sweep 4, fresh25 unpaced)",
    )
    p.add_argument(
        "--port", type=int, help="Opt in to a local SearXNG container instead of the default DDGS search"
    )
    p.add_argument("--fresh25", action="store_true")
    p.add_argument("--search-only", action="store_true")
    p.add_argument(
        "--accept-errors", action="store_true", help="Keep isolated residual failures after backoff"
    )
    args = p.parse_args()
    if args.port is not None and not 1024 <= args.port <= 65535:
        p.error("Invalid loopback port")
    configure(args.port)
    starts_per_second = args.max_starts if args.max_starts is not None else (0 if args.fresh25 else 4)
    if "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ:
        raise RuntimeError("Do not pass model credentials to the search worker")
    if len(set(args.jobs)) != len(args.jobs):
        raise ValueError("Repeated input file")
    # Never run two search pools concurrently. Network I/O for the next block
    # overlaps only the current block's rate-limited public book extraction.
    engine = "searxng" if PORT else "ddgs"
    database = engine + ("-fresh25.sqlite" if args.fresh25 else "-full.sqlite")
    if any(p.name.startswith("repeat25-") != args.fresh25 for p in args.jobs):
        raise ValueError("Keep the fresh run independent")
    with ThreadPoolExecutor(2) as blocks:
        list(
            blocks.map(
                lambda p: batch(p, args.workers, database, args.search_only, args.accept_errors), args.jobs
            )
        )
