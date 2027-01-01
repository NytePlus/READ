# 实验目的：只投影当前句之前、同一章节真实检索过的公开书号，供疑词缺少文库佐证时补查。
# Snapshots | public book limit per sentence | labels | future rows
#         4 |                              3 |      0 | 0
"""No corpus text or ASR hypotheses are exported to the network client."""

from collections import defaultdict

from audit_live24 import LIVE, prepare, read, store
from audit_live24_editions import EditionSources

from exp.postedit_context import position
from model.backends.live_search import archive_host
from model.backends.public_library import book_url


def projection(nround, strict, items):
    source = LIVE / (".", "live2", "live3", "fresh4")[nround - 1]
    supplement = source if nround == 4 else LIVE / "live3"
    key = ("enhancedStrict" if strict else "enhanced") + str(nround)
    dest = LIVE / key
    snap = EditionSources(source, supplement, dest, distinct=strict)
    requests = read(dest / "attempts.json")
    stems = {r["n"]: r["prefixes"] for r in read(LIVE / "prefixes.json")}
    seen = defaultdict(list)
    manifest = {}

    def keypos(row):
        _, ds, q, _, _, _ = row
        return (ds, *position(ds, q["id"]))

    for n, ds, q, draft, _, plan in sorted(items, key=keypos):
        group, index = position(ds, q["id"])
        books = []
        for k in requests[n - 1]["calls"]:
            data = (
                snap.editions
                if k in ("edition", "term")
                else snap.extra
                if k.startswith("source_")
                else snap.base
            )
            books.extend(b for h in data[n, k.removeprefix("source_")]["hits"] if (b := book_url(h["url"])))
        links = read(dest / "single" / "requests" / q["id"] / "proof.json")["links"]
        previous = seen[ds, group]
        assert all(t < index for t, _ in previous)
        if stems[n] and not any(archive_host(d["site"]) for d in links.values()):
            old = list(dict.fromkeys(url for t, urls in reversed(previous) for url in urls))[:3]
            if old:
                manifest[q["id"]] = [dict(url=url, stems=stems[n]) for url in old]
        previous.append((index, list(dict.fromkeys(books))))
    return manifest


if __name__ == "__main__":
    out = LIVE / "chapter05"
    out.mkdir(exist_ok=True)
    items = list(prepare())
    pairs = {}
    for i, name in enumerate(("first", "second", "third", "fourth"), 1):
        for strict in (False, True):
            label = "distinct" + str(i) if strict else name
            manifest = projection(i, strict, items)
            for tasks in manifest.values():
                for job in tasks:
                    pairs[job["url"], tuple(job["stems"])] = job
            store(out / (label + ".json"), manifest)
            print(label, len(manifest), sum(map(len, manifest.values())))
    store(out / "requests.json", list(pairs.values()))
    print("unique book/prefix requests", len(pairs))
