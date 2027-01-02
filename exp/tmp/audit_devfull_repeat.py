# 实验目的：固定 24 句四路原稿与历史，比较两种实时检索及恢复原始 Flash 初稿和工具计划的对照。
# Plan and engine      | Utterances | First calls | Total calls | Distinct
# Fresh + SearXNG      |         24 |         119 |         155 |      152
# Same plan + DDGS     |         24 |         119 |         145 |      142
# Archive plan + DDGS  |         24 |         119 |         144 |      142
"""Hold the evaluation inputs fixed, isolate the drafts and either retrieve or restore only tool plans."""

import argparse
import fcntl
import os
import resource
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_devfull_plan import DX, call_one, editor, line, rows
from audit_devfull_evidence import PROVIDER


def matched_contexts(old, live):
    """Use identical history tails, then also equalize evidence length. No text is added."""
    from model.probability.bayes05 import UNIT, MAX_UNITS, tail

    histories = []
    passages = []
    for prompt in (old, live):
        history, evidence, final = prompt.split("\n")
        assert final == "" and len(UNIT.findall(prompt)) <= MAX_UNITS
        histories.append(history)
        passages.append(evidence)
    short, long = sorted(histories, key=lambda s: len(UNIT.findall(s)))
    assert long.endswith(short)
    limit = min(len(UNIT.findall(p)) for p in passages)
    for name, history, cap in (("short", short, None), ("equal", short, limit), ("long", long, limit)):
        for side, evidence in zip(("archive", "live"), passages, strict=True):
            piece = evidence if cap is None else tail(evidence, cap)
            prompt = history + "\n" + piece + "\n"
            assert len(UNIT.findall(prompt)) <= MAX_UNITS
            yield name + "_" + side, prompt


def inputs():
    from audit_short24 import SIZES, cohort, queries_for

    items = cohort()
    assert len(items) == 24
    result = {}
    for item, q in zip(items, queries_for(items, "prev20"), strict=True):
        u = q["id"]
        if u in result or q["current"] != item["q"]["current"]:
            raise ValueError("Unexpected held subset")
        result[u] = dict(id=u, ds=item["ds"], hyp=q["current"], history=q["history"])
    assert Counter(q["ds"] for q in result.values()) == SIZES
    return result


def prepare():
    data = inputs()
    for d in ("web", "cache", "final", "input", "chapter", "resolved", "run", "acoustic", "report"):
        (DX / d).mkdir(exist_ok=True, parents=True)
    path = DX / "cache" / "plans.jsonl"
    with path.open("a+") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = list(rows(path))
        for i, r in enumerate(done):
            q = list(data.values())[i]
            assert q["id"] == r["id"] and r["sha"] == editor(q).plan_fingerprint(q["hyp"]) and not r["reused"]
        with ThreadPoolExecutor(12) as pool:
            for row in pool.map(lambda q: call_one(q, {}), list(data.values())[len(done) :]):
                fp.write(line(row))
                fp.flush()
                done.append(row)
    print(
        "fresh plans",
        len(done),
        "skipped",
        sum("skip" in v for v in done),
        "calls",
        sum(v.get(k, {}).get("requests", 0) for v in done for k in ("draft", "spell", "source")),
    )
    assert len(done) == 24


def archive_plan():
    """Project the original draft and tool inputs only. Never read a result or an evaluated target."""
    from audit_live24 import LIVE, prepare as archived, read
    from audit_devfull_evidence import ENGINE

    if ENGINE != "ddgs" or DX.parent.name != "oldplan":
        raise ValueError("Use a separate DDGS archive-plan directory")
    for d in ("web", "cache", "final", "input", "chapter", "resolved", "run", "acoustic", "report"):
        (DX / d).mkdir(exist_ok=True, parents=True)
    records = []
    for q, (n, ds, old, draft, _, spell) in zip(inputs().values(), archived(), strict=True):
        assert q["ds"] == ds and q["id"] == old["id"] and q["history"] == old["history"]
        assert q["hyp"] == old["current"] and draft["finish"] == "stop"
        e = editor(q)
        src = read(LIVE / "plans" / f"{n}.json")
        assert src["key"] == e._source().fingerprint(q["hyp"])
        records.append(
            dict(
                id=q["id"],
                sha=e.plan_fingerprint(q["hyp"]),
                reused=True,
                draft=draft,
                spell=spell,
                source=src["plan"],
            )
        )
    assert len(records) == 24
    write(DX / "cache" / "plans.jsonl", records)
    print("restored original drafts and plans", len(records))


def cases():
    data = inputs()
    cache = list(rows(DX / "cache" / "plans.jsonl"))
    assert [r["id"] for r in cache] == list(data)
    for r in cache:
        q = data[r["id"]]
        assert r["sha"] == editor(q).plan_fingerprint(q["hyp"])
        assert r["reused"] == (DX.parent.name == "oldplan")
        yield q, r


def export(phase):
    from audit_devfull_evidence import collect, digest, save, replies, task

    jobs = {}
    primary = replies("repeat25-base") if phase == "ed" else None
    for q, r in cases():
        if "skip" in r:
            continue
        ds = q["ds"]
        a = task(ds, q, r) if phase == "base" else collect(ds, q, r, primary)[0]
        if a:
            jobs[digest(a)] = a
    save("repeat25-" + phase, jobs)


def check_origin(q, record):
    candidate = record["candidate"]
    expected = editor(q, provider_id=PROVIDER).fingerprint(q["hyp"])
    if not (
        record["id"] == q["id"] == candidate["id"]
        and candidate["search_provider"] == PROVIDER
        and candidate["request_sha256"] == expected
    ):
        raise ValueError("Stale source or different search provider")


def verify():
    from audit_devfull_evidence import replies
    from audit_devfull_finish import resolve

    primary, additional = replies("repeat25-base"), replies("repeat25-ed")
    path = DX / "resolved" / "candidates.jsonl"
    data = list(cases())
    with path.open("a+") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = list(rows(path))
        for i, r in enumerate(done):
            check_origin(data[i][0], r)

        def call(pair):
            q, r = pair
            result = resolve(q["ds"], q, r, primary, additional)
            check_origin(q, result)
            return result

        with ThreadPoolExecutor(6) as pool:
            for row in pool.map(call, data[len(done) :]):
                fp.write(line(row))
                fp.flush()
                done.append(row)
    print("fresh output", len(done), "web", sum((Counter(v["web"]) for v in done), Counter()))
    assert len(done) == 24


def write(path, records):
    output = "".join(map(line, records))
    if not path.exists():
        with path.open("x") as f:
            f.write(output)
    if path.read_text() != output:
        raise ValueError("An input has changed")


def chapter(save_cache):
    from audit_short24 import SIZES
    from exp.chapter_sources import project, citations
    from audit_devfull_evidence import digest, save, replies

    data = inputs()
    selected = {}
    for r in rows(DX / "resolved" / "candidates.jsonl"):
        check_origin(data[r["id"]], r)
        selected[r["id"]] = r["candidate"]
    assert list(selected) == list(data)
    from exp.postedit import candidate

    (DX / "direct").mkdir(exist_ok=True)
    drafts = {
        q["id"]: candidate(
            editor(q),
            q["ds"],
            q["id"],
            q["hyp"],
            "en",
            r["draft"] if not (r["draft"] or {}).get("failure") else None,
        )
        for q, r in cases()
    }
    jobs = {}
    for ds in SIZES:
        choices = {u: r for u, r in selected.items() if r["dataset"] == ds}
        assert len(choices) == SIZES[ds]
        write(DX / "direct" / (ds + ".jsonl"), [drafts[u] for u in choices])
        write(DX / "final" / (ds + ".jsonl"), choices.values())
        write(DX / "input" / (ds + ".jsonl"), [dict(id=u, hyp=data[u]["hyp"]) for u in choices])
        for entries in project(ds, choices).values():
            for job in entries:
                jobs[digest(job)] = job
    name = "repeat25-chapter"
    save(name, jobs)
    if save_cache:
        result = replies(name)
        path = DX / "chapter" / "books.jsonl"
        write(path, [dict(**job, fragments=result[k]["fragments"]) for k, job in jobs.items()])
        for ds in SIZES:
            choices = {u: r for u, r in selected.items() if r["dataset"] == ds}
            quotes = citations(ds, {u: data[u]["hyp"] for u in choices}, choices, path)
            print(ds, "chapter excerpts", len(quotes))


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.pop("SSLKEYLOGFILE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "archive-plan", "base", "ed", "verify", "chapter", "cache"])
    a = p.parse_args()
    if a.action == "archive-plan":
        archive_plan()
    elif a.action == "prepare":
        prepare()
    elif a.action in {"base", "ed"}:
        export(a.action)
    elif a.action == "verify":
        verify()
    else:
        chapter(a.action == "cache")
