# 实验目的：在未查询过的同类公开请求上交叉比较 6 与 16 个实际搜索工作线程，缓存不计入测速。
# Workers | Queries | Seconds | Nonempty | Empty | Exhausted
#       6 |     256 |  43.004 |      200 |    56 |         0
#      16 |     256 |  33.222 |      199 |    57 |         0
"""Profile the real workload without querying an item twice for benchmarking."""

import argparse
import fcntl
import functools
import json
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

from ddgs.http_client import HttpClient
import audit_devfull_web as web

GROUPS = (6, 16, 16, 6)
SIZE = {"archive": 14, "general": 10, "phrase": 12, "source_archive": 14, "source_general": 14}


def observe(http):
    request = HttpClient.request

    @functools.wraps(request)
    def observed(*args, **kwargs):
        url = kwargs.get("url", "") or next(
            (a for a in args if isinstance(a, str) and a.startswith("https://")), ""
        )
        site = urlsplit(url).hostname or "other"
        try:
            response = request(*args, **kwargs)
            label = str(response.status_code)
            sample = response.text[:4000].casefold()
            if any(
                p in sample
                for p in (
                    "verify you are human",
                    "security challenge",
                    "unusual traffic",
                    "are you a robot",
                    "<title>captcha",
                    "<title>access denied",
                )
            ):
                label += "-challenge"
            with web.lock:
                http[(site, label)] += 1
            return response
        except Exception as exc:
            info = str(exc).casefold()
            kind = next(
                (
                    p
                    for p in (
                        "eof",
                        "reset",
                        "timed out",
                        "timeout",
                        "refused",
                        "tls",
                        "dns",
                        "certificate",
                        "closed",
                    )
                    if p in info
                ),
                "other",
            )
            with web.lock:
                http[(site, kind)] += 1
            raise

    HttpClient.request = observed


def samples(db, path, quota):
    jobs = [json.loads(line) for line in path.open()]
    for item in jobs:
        web.validate(item)
    todo = dict.fromkeys(tuple(k) for j in jobs for k in j["calls"])
    fresh = [k for k in todo if web.load(db, k) is None]
    groups = [[] for _ in GROUPS]
    for name, n in quota.items():
        pool = sorted((x for x in fresh if x[0] == name), key=web.digest)
        assert len(pool) >= len(groups) * n
        for i, g in enumerate(groups):
            g.extend(pool[i : n * len(groups) : len(groups)])
    return [sorted(g, key=lambda j: web.digest(["order", *j])) for g in groups]


def profile(db, paths, probe=False, reverse=False):
    http = Counter()
    if not web.PORT:
        observe(http)
    groups = samples(db, paths, {k: 1 + int(k == "archive") for k in SIZE} if probe else SIZE)
    order = (16, 6, 6, 16) if reverse else GROUPS
    for i, (n, items) in enumerate(zip(order, groups, strict=True)):
        http.clear()
        web.peak = 0
        begin = time.monotonic()
        counts = Counter()
        with ThreadPoolExecutor(n) as pool:
            jobs = {pool.submit(web.search, j): j for j in items}
            for fut in as_completed(jobs):
                row = fut.result()
                web.put(db, jobs[fut], row)
                counts[row["status"]] += 1
                for entry in row.get("attempts", []):
                    http[entry["engine"], entry["status"]] += 1
        elapsed = time.monotonic() - begin
        result = dict(
            at=web.stamp(),
            block=i,
            workers=n,
            peak=web.peak,
            size=len(items),
            elapsed=round(elapsed, 3),
            counts=dict(counts),
            http={" ".join(k): v for k, v in http.items()},
        )
        print(json.dumps(result, sort_keys=True), flush=True)
        if probe or counts["error"] >= len(items) / 4:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", type=Path)
    p.add_argument("--port", type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    web.configure(args.port)
    if "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ:
        raise RuntimeError("Do not pass model credentials to the search worker")
    database = "searxng-full.sqlite" if web.PORT else "ddgs-full.sqlite"
    with open("queries.lock", "a") as guard, sqlite3.connect(database, timeout=60) as db:
        db.execute("create table if not exists requests (k text primary key, result text not null)")
        fcntl.flock(guard, fcntl.LOCK_EX)
        profile(db, args.batch, args.probe, args.reverse)
