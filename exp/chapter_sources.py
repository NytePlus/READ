"""Prepare bounded book requests, restricted to earlier searches in the same chapter."""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from exp.postedit_context import position
from model.backends.chapter_sources import excerpt
from model.backends.public_library import book_url


def validate(books, stems):
    if (
        not isinstance(books, list)
        or len(books) > 3
        or any(not isinstance(b, str) or not b or book_url(b) != b for b in books)
    ):
        raise ValueError("Expected at most three canonical public books")
    if (
        not isinstance(stems, list)
        or len(stems) > 4
        or any(not isinstance(s, str) or not re.fullmatch("[a-z]{4}", s) for s in stems)
    ):
        raise ValueError("Expected at most four cue prefixes")


def project(dataset, rows, *, order=position):
    grouped = defaultdict(list)
    result = {}
    for uid, r in rows.items():
        group, num = order(dataset, uid)
        m = r["chapter"]
        validate(m["books"], m["stems"])
        grouped[group].append((num, uid, m))
    for group in grouped.values():
        previous = []
        last = -1
        for num, uid, meta in sorted(group):
            if num <= last:
                raise ValueError("Duplicate position")
            if previous and meta["stems"]:
                result[uid] = [dict(url=url, stems=meta["stems"]) for url in previous]
            previous = list(dict.fromkeys(meta["books"] + previous))[:3]
            last = num
    return result


def citations(dataset, data, rows, cache, *, order=position):
    manifest = project(dataset, rows, order=order)
    entries = {}
    if cache:
        with cache.open() as f:
            for row in map(json.loads, f):
                validate([row["url"]], row["stems"])
                key = row["url"], tuple(row["stems"])
                raw = row["fragments"]
                if (
                    key in entries
                    or not isinstance(raw, list)
                    or len(raw) > 48
                    or any(not isinstance(x, str) or len(x) > 2000 for x in raw)
                ):
                    raise ValueError("Invalid chapter cache row")
                entries[key] = row
    result = {}
    for u, jobs in manifest.items():
        keys = [(x["url"], tuple(x["stems"])) for x in jobs]
        if any(k not in entries for k in keys):
            raise ValueError("Missing requested chapter cache entry")
        text, _ = excerpt(data[u], [entries[k] for k in keys])
        if text:
            result[u] = text
    return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    src = {}
    for row in map(json.loads, a.candidates.read_text().splitlines()):
        if row["dataset"] != a.candidates.stem or row["id"] in src:
            p.error("Unexpected dataset or duplicate row")
        src[row["id"]] = row
    requests = project(a.candidates.stem, src)
    unique = {(job["url"], tuple(job["stems"])): job for tasks in requests.values() for job in tasks}
    with a.out.open("x") as f:
        json.dump(list(unique.values()), f)
