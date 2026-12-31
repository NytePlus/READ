# 实验目的：在检索结果漂移时，用相同工具补查公开版次，仅保留合法书号。
# Base queries | max DDGS scopes per request
#           24 | 2
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from model.backends.live_search import SEARCH_ID, edition_queries, search_once


def fetch(task):
    n, q, k = task
    attempts = []
    for stage in [k, "alt" + k]:
        start = datetime.now(timezone.utc).isoformat()
        try:
            hits = search_once(q, archive=True, stage=stage)
        except OSError:
            hits = []
        attempts.append(dict(stage=stage, at=start, count=len(hits)))
        if hits:
            break
    return dict(n=n, scope=k, query=q, hits=hits, at=start, attempts=attempts, provider=SEARCH_ID)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("queries", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--needed", type=Path, required=True, help="IDs projected by the snapshot pass")
    args = p.parse_args()
    needed = set(json.loads(args.needed.read_text()))
    jobs = []
    for x in json.loads(args.queries.read_bytes()):
        if x["n"] not in needed:
            continue
        for query, scope in x["queries"]:
            if scope == "archive" and isinstance(query, str) and 0 < len(query) < 85:
                jobs.extend((x["n"], q, k) for q, k in edition_queries(query))
    if len({(i, role) for i, q, role in jobs}) != len(jobs):
        raise ValueError("Duplicate edition search")
    with args.out.open("x") as out, ThreadPoolExecutor(3) as pool:
        for row in pool.map(fetch, jobs):
            print(row["n"], row["scope"], len(row["hits"]), flush=True)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
