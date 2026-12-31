# 实验目的：通过 DDGS 重做已验证的公开查询，记录每次检索时间、状态和命中数。
# Query group    | initial | retries on empty or error
# Public cues    |      71 | 31
# Source queries |      48 | 17
"""Run on the internet client. No Flash key, current sentences or references needed."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from model.backends.live_search import SEARCH_ID, search_once


def fetch(task):
    n, query, scope, stage = task
    at = datetime.now(timezone.utc).isoformat()
    try:
        hits = search_once(query, archive=scope == "archive", stage=stage)
        status = "ok" if hits else "empty"
    except OSError:
        hits, status = [], "error"
    return dict(
        n=n, provider=SEARCH_ID, stage=stage, at=at, query=query, scope=scope, hits=hits, status=status
    )


def jobs(args):
    items = json.loads(args.queries.read_bytes())
    tasks = [(x["n"], query, kind, args.stage) for x in items for query, kind in x["queries"]]
    if not all(
        isinstance(i, int) and 0 < len(q) < 85 and s in ("archive", "general", "phrase")
        for i, q, s, _ in tasks
    ):
        raise ValueError("Expected short, prevalidated query bundles")
    if len({(i, s) for i, _, s, _ in tasks}) != len(tasks):
        raise ValueError("Duplicate scope")
    if args.retry:
        first = list(map(json.loads, args.retry.read_text().splitlines()))
        old = [(r["n"], r["query"], r["scope"]) for r in first]
        if old != [t[:3] for t in tasks]:
            raise ValueError("Mismatched primary results")
        tasks = [t for t, row in zip(tasks, first, strict=True) if not row["hits"]]
    return tasks


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("queries", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stage", choices=("r1", "fallback", "title", "titlefallback"), default="r1")
    p.add_argument("--retry", type=Path, help="Previous results for the same ordered query bundle")
    args = p.parse_args()
    if args.stage.endswith("fallback") != bool(args.retry):
        p.error("Only fallback and titlefallback require --retry")
    tasks = jobs(args)
    with args.out.open("x") as f, ThreadPoolExecutor(3) as pool:
        for row in pool.map(fetch, tasks):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(row["n"], row["scope"], row["status"], len(row["hits"]), flush=True)
