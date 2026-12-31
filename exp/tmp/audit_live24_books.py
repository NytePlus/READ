# 实验目的：从各句实时检索的公共图书中独立查找疑词前缀，不跨句共享书目选择。
# Source | pages per sentence | max excerpts/book
# DDGS   | 10                 | 12
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from model.backends.public_library import book_text, fragments, requested_books


def index(file):
    return {(r["n"], r["scope"]): r for r in map(json.loads, Path(file).read_text().splitlines())}


def collect(base, extra, prefixes):
    jobs = {}
    for row in prefixes:
        n, keys = row["n"], row["prefixes"]
        streams = (
            extra.get((n, "archive")),
            base.get((n, "archive")),
            base.get((n, "phrase")),
            extra.get((n, "general")),
            base.get((n, "general")),
        )
        ordered = [i for x in streams if x for i in x["hits"]]
        for url in requested_books(ordered, keys):
            jobs.setdefault(url, []).append((n, keys))
    return jobs


if __name__ == "__main__":
    os.umask(0o077)
    base = index("r1.jsonl")
    base.update(index("fallback.jsonl"))
    extra = index("title.jsonl")
    extra.update(index("titlefallback.jsonl"))
    prefixes = json.loads(Path("prefixes.json").read_bytes())
    jobs = collect(base, extra, prefixes)
    print("public sources", len(jobs), flush=True)
    with open("library.jsonl", "x") as f:
        for url, rows in jobs.items():
            text = book_text(url)
            for n, keys in rows:
                extracts = fragments(text, keys)
                data = dict(
                    n=n,
                    url=url,
                    at=datetime.now(timezone.utc).isoformat(),
                    chars=len(text),
                    fragments=extracts,
                )
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
                f.flush()
                print(n, url.split("/")[-1], len(text), len(extracts), flush=True)
            time.sleep(1)
