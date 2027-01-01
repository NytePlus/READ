# 实验目的：对初稿有改词或罕见长词的输入询问一次 Flash 是否需要查询，仅导出经过筛选的公开关键词。
# Dataset | LS-clean | LS-other | ASRU-test | TALCS-test | requests before deduplication
# Plans   |       20 |       40 |       907 |        171 | 1138
import argparse
import fcntl
import json
import os
import resource
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_full05_draft import ROOT, SIZES, editor, get, line

from eval.postedit import parse
from model.backends.llm_postedit import PostEditError
from model.backends.term_postedit import approved, identifier, planner, uncertain


def records(path):
    if path.exists():
        with path.open() as f:
            for s in f:
                if s.endswith("\n"):
                    yield json.loads(s)


def draft(ds, data, hist):
    result = {}
    lang = "en" if ds.startswith("LS-") else "zh-en"
    for r in records(ROOT / "draft" / (ds + ".jsonl")):
        u = r["id"]
        hyp = data[u]
        if u in result or r["sha"] != editor(hist[u][1]).fingerprint(hyp):
            raise ValueError("Stale or duplicate draft")
        raw = r["raw"]
        text, reason = parse(hyp, raw, lang) if raw else (hyp, r.get("failure", "empty"))
        result[u] = (text, reason, raw, identifier(line(r)))
    return result


def guarded(fn):
    for delay in (2, 5, 15, 30):
        try:
            return fn()
        except PostEditError as exc:
            if any(
                x in str(exc)
                for x in (
                    "HTTP 400",
                    "Invalid token usage",
                    "Unsupported completion",
                    "Malformed gateway response",
                )
            ):
                return {"failure": "tool_declined"}
            if not any(k in str(exc) for k in ("HTTP 5", "HTTP 429", "Gateway failure", "HTTP 408")):
                raise
            time.sleep(delay)
    raise RuntimeError("Temporary gateway failures, resume the job")


def run(ds, workers):
    data, hist = get(ds)
    lang = "en" if ds.startswith("LS-") else "zh-en"
    src = draft(ds, data, hist)
    path = ROOT / "term" / (ds + ".jsonl")
    if not src:
        return
    index = ROOT / "prior" / ("ls.sqlite" if lang == "en" else "mixed.sqlite")
    with sqlite3.connect(index.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        freq = dict(db.execute("select term,doc from vocab"))

    def one(u):
        text, reason, raw, sha = src[u]
        hyp = data[u]
        prev = hist[u][1]
        row = dict(id=u, sha=sha)
        if not raw or raw["finish"] != "stop" or not uncertain(hyp, text, freq):
            return row
        plan = guarded(lambda: planner(lang, prev).plan(hyp))
        row["usage"] = {
            k: plan[k] for k in ("requests", "input_tokens", "output_tokens", "failure") if k in plan
        }
        try:
            q = approved(hyp, text, lang, prev, plan)
        except ValueError:
            q = ""
        if q:
            row.update(plan=plan, token=identifier(q))
        return row

    with path.open("a+") as f, ThreadPoolExecutor(workers) as pool:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen = set()
        stats = Counter()

        def count(row):
            u = row["id"]
            if u in seen or src[u][-1] != row["sha"]:
                raise ValueError("Stale plan")
            seen.add(u)
            stats.update(done=1, planned=int("usage" in row), requested=int("plan" in row))

        for row in records(path):
            count(row)
        todo = [u for u in src if u not in seen]
        print("plan", ds, len(todo), stats)
        for i in range(0, len(todo), 64):
            for row in pool.map(one, todo[i : i + 64]):
                count(row)
                f.write(line(row))
            f.flush()
            if i % 512 == 0:
                print(ds, i, stats)
        print("done", ds, stats)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.pop("SSLKEYLOGFILE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+", choices=SIZES)
    p.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    a = p.parse_args()
    for ds in a.datasets:
        run(ds, a.workers)
