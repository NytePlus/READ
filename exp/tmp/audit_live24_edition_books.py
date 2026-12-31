# 实验目的：对未匹配可信版本的输入，提取补充书目中的短佐证，避免复用其他句的书目。
# Extra lookups | max book IDs | supports
#       2/input |     10/input | primary query, quoted name
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from model.backends.public_library import book_text, fragments, requested_books


def index(file):
    return {(r["n"], r["scope"]): r for r in map(json.loads, Path(file).read_text().splitlines())}


def collect(root, prefixes):
    idx = index(root / "editions.jsonl")
    if (root / "term.jsonl").is_file():
        idx.update(index(root / "term.jsonl"))
    existing = {
        (r["n"], r["url"]) for r in map(json.loads, (root / "library.jsonl").read_text().splitlines())
    }
    needed = set(json.loads((root / "needs.json").read_text()))
    jobs = {}
    for row in prefixes:
        n, keys = row["n"], row["prefixes"]
        if n not in needed:
            continue
        hits = [h for k in ["edition", "term"] for h in idx.get((n, k), {}).get("hits", [])]
        for url in requested_books(hits, keys):
            if (n, url) not in existing:
                jobs.setdefault(url, []).append((n, keys))
    return jobs


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("prefixes", type=Path)
    args = p.parse_args()
    prefixes = json.loads(args.prefixes.read_bytes())
    jobs = collect(args.root, prefixes)
    print("books", len(jobs), flush=True)
    with (args.root / "extra-books.jsonl").open("x") as f:
        for url, rows in jobs.items():
            text = book_text(url)
            for n, keys in rows:
                docs = fragments(text, keys)
                data = dict(
                    n=n, url=url, at=datetime.now(timezone.utc).isoformat(), chars=len(text), fragments=docs
                )
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
                f.flush()
                print(n, url.split("/")[-1], len(text), len(docs), flush=True)
            time.sleep(1)
