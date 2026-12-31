# 实验目的：锁定全部 24 句的模型查询和校稿规则，在独立检索快照上复核第五路的稳定性。
# Queries | policies | outputs per sentence
#     119 |        1 | 1
"""Use fresh search responses for every scope. Reuse Flash only for identical requests."""

import argparse
import os
import resource
from concurrent.futures import ThreadPoolExecutor
from audit_live24 import LIVE, prepare, read, store, verify
from audit_live24_enrich import Sources
from audit_live24_number import freeze
from audit_live24_replay import compare


def needs(directory, items, sources):
    """Project only row numbers requiring further edition searches. No labels."""
    from model.backends.live_search import archive_host
    from model.backends.public_sources import prefixes

    unresolved = []
    for n, _, q, _, _, plan in items:
        links = read(directory / "single" / "requests" / q["id"] / "proof.json")["links"]
        if any(archive_host(v["site"]) for v in links.values()):
            continue
        stems = prefixes(plan, read(LIVE / "plans" / f"{n}.json")["plan"])
        if stems and sources.base.get((n, "archive"), {}).get("query"):
            unresolved.append(n)
    store(directory / "needs.json", unresolved)
    return unresolved


def main(root, distinct_from=None):
    (LIVE / "verified").mkdir(exist_ok=True)
    sources = Sources("single", distinct_from or root, distinct=distinct_from is not None)
    sources.root = root
    assert len(sources.base) == 71 and len(sources.extra) == 48
    dest = root / "single"
    items = list(prepare())
    with ThreadPoolExecutor(3) as pool:
        records = list(
            pool.map(
                lambda x: verify(x, sources=sources.base, dest=dest, name="single", extra=sources), items
            )
        )
    store(dest / "candidates.json", records)
    freeze(root)
    data = [compare(item, sources) for item in items]
    print("edition candidates", len(needs(root, items, sources)))
    books = [k for _, urls, _ in data for k in urls]
    assert set(books) == set(sources.library) and len(set(books)) == len(books)
    print("matched", len(data), "public queries", sum(x[0] for x in data), "book pairs", len(books))


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--distinct-from", help="A previous web snapshot to filter more strictly")
    args = p.parse_args()
    main(LIVE / args.folder, LIVE / args.distinct_from if args.distinct_from else None)
