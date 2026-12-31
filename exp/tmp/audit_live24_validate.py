# 实验目的：统计各轮实时查询、证据和开放书目，离线核对元数据、测试集镜像和连续词重叠。
# Snapshot | DDGS calls | queries | nonempty | distinct public books
#        1 |        167 |     119 |      101 | 61
#        2 |        160 |     119 |      106 | 61
#        3 |        163 |     119 |      103 | 55
#        4 |        162 |     119 |      101 | 56
"""Read-only metadata audit after candidate generation. Reports contain no API replies."""

from collections import Counter
import csv
import json
import os

from audit_live24 import LIVE, read, prepare
from audit_live24_enrich import Sources
from audit_live24_editions import EditionSources
from model.backends.spelling import _BLOCK, grams


def dump(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def inspect(directory, items, refs, *, filtered=None):
    snap = Sources("single", directory)
    outputs = filtered or directory
    searches = [
        r
        for file in ("r1", "fallback", "title", "titlefallback")
        for r in map(json.loads, (directory / (file + ".jsonl")).read_text().splitlines())
    ]
    books = [
        r
        for file in ["library.jsonl", "library-more.jsonl"]
        if (directory / file).exists()
        for r in map(json.loads, (directory / file).read_text().splitlines())
    ]
    stats = Counter()
    fields = []
    observed = [x for x in snap.base.values()] + [x for x in snap.extra.values()]
    assert len(observed) == 119
    assert all(r["provider"].startswith("ddgs-9.16.3") for r in searches)
    stats.update(
        calls=len(searches),
        logical=len(observed),
        nonempty=sum(bool(r["hits"]) for r in observed),
        books=len({r["url"] for r in books}),
        body=len({r["url"] for r in books if r["chars"]}),
        excerpts=len({r["url"] for r in books if r["fragments"]}),
        pairs=len(books),
    )
    for n, ds, q, draft, _, plan in items:
        uid = q["id"]
        proof = read(outputs / "single" / "requests" / uid / "proof.json")
        output = read(outputs / "single" / "requests" / uid / "output.json")
        record = read(outputs / "number" / "requests" / uid / "output.json")
        stats["link_count"] += len(proof["links"])
        stats["link_rows"] += bool(proof["links"])
        stats["edits"] += bool(output["raw"]["verified"])
        stats["number_edits"] += bool(record.get("meta") and record["meta"].get("accepted"))
        stats["source_plans"] += bool("lookup" in read(LIVE / "plans" / f"{n}.json")["plan"])
        stats["base_plans"] += bool("lookup" in plan)
        for d in proof["evidence"]:
            text = d["title"] + " " + d["snippet"]
            hidden = grams(q["current"]) | grams(draft["generated"])
            assert not grams(text) & hidden and not _BLOCK.search(" ".join(d.values()))
            linked = d in proof["links"].values()
            overlap = grams(text) & grams(refs[uid])
            stats["evidence"] += 1
            stats["ref_overlap"] += bool(overlap)
            stats["ref_overlap_linked"] += bool(overlap and linked)
            fields.append(
                dict(
                    number=n,
                    linked=int(linked),
                    site=d["site"],
                    title=d["title"],
                    url=d["url"],
                    overlapping_ngrams=len(overlap),
                )
            )
    print(outputs.name, dict(stats))
    dump(outputs / "source-list.csv", fields)
    return dict(stats), searches


if __name__ == "__main__":
    os.umask(0o077)
    items = list(prepare())
    path = LIVE.parent / "context24-recall/report/sentences.csv"
    with path.open(encoding="utf-8-sig") as f:
        refs = {r["id"]: r["reference"] for r in csv.DictReader(f) if r["prompt"] == "g11"}
    reports = []
    old = None
    policies = []
    directories = [LIVE, LIVE / "live2"]
    if (LIVE / "live3/number/candidates.json").is_file():
        directories.append(LIVE / "live3")
    if (LIVE / "fresh4/number/candidates.json").exists():
        directories.append(LIVE / "fresh4")
    for i, path in enumerate(directories, 1):
        stats, rows = inspect(path, items, refs)
        filtered = LIVE / f"filtered{i}"
        if (filtered / "number/candidates.json").exists():
            strict, _ = inspect(path, items, refs, filtered=filtered)
            stats["filtered_overlaps"] = strict["ref_overlap"]
        for strict in (False, True):
            extra = LIVE / "live3" if i < 4 else path
            folder = ("enhancedStrict" if strict else "enhanced") + str(i)
            if not (LIVE / folder / "attempts.json").exists():
                continue
            snap = EditionSources(path, extra, LIVE / folder, distinct=strict)
            counters, _ = inspect(path, items, refs, filtered=LIVE / folder)
            calls = read(LIVE / folder / "attempts.json")
            retry = [
                snap.editions[r["n"], scope]
                for r in calls
                for scope in r["calls"]
                if scope in ("edition", "term")
            ]
            assert sum(r["edition_queries"] for r in calls) == len(retry)
            assert all(r["provider"].startswith("ddgs-9.16.3") for r in retry)
            policies.append(
                dict(
                    snapshot=i,
                    strict=int(strict),
                    supplement_source=extra.name,
                    eligible=sum(r["edition_queries"] > 0 for r in calls),
                    queries=len(retry),
                    actual_calls=sum(len(r["attempts"]) for r in retry),
                    nonempty=sum(bool(r["hits"]) for r in retry),
                    used=sum(r["edition_used"] for r in calls),
                    book_pairs=sum(r["public_books"] for r in calls),
                    evidence=counters["evidence"],
                    ref_overlap=counters["ref_overlap"],
                    linked_overlap=counters["ref_overlap_linked"],
                )
            )
        queries = {
            (r["n"], r["scope"], stage): r
            for stage, paths in (
                ("base", Sources("single", path).base),
                ("source", Sources("single", path).extra),
            )
            for r in paths.values()
        }
        reports.append(dict(snapshot=i, started=min(r["at"] for r in rows), **stats))
        if old is not None:
            assert old.keys() == queries.keys() and all(
                old[k]["query"] == q["query"] for k, q in queries.items()
            )
            stats["changed_vs_first"] = sum(old[k]["hits"] != q["hits"] for k, q in queries.items())
            print("changed search bundles", stats["changed_vs_first"])
        reports[-1]["changed_vs_first"] = stats.get("changed_vs_first", 0)
        if old is None:
            old = queries
    dump(LIVE / "network.csv", reports)
    if policies:
        dump(LIVE / "supplement.csv", policies)
