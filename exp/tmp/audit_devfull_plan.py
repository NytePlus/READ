# 实验目的：在完整 LS-clean 与 ASRU-test 上逐句执行 Dev 直接稿和两组强制工具规划，不用训练库或罕见词开关。
# Dataset    | Inputs | Reused drafts | Rejected drafts | Cut short | Completed API calls
# LS-clean   |   2620 |            87 |               7 |         2 |                7741
# ASRU-test  |  16152 |         16146 |               2 |        20 |               32260
"""The source is a causal projection. Calls are cached on the cluster only."""

import argparse
import fcntl
import json
import os
import resource
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from audit_full05_draft import ROOT, SIZES as ORIGINAL_SIZES, line
from exp.postedit import hypotheses
from model.backends.grounded_postedit import GroundedPostEditor
from model.backends.llm_postedit import PostEditError

SIZES = {key: ORIGINAL_SIZES[key] for key in ("LS-clean", "ASRU-test")}
DX = Path(os.environ["DEVFULL"])


def rows(path):
    with path.open() as fp:
        for s in fp:
            if not s.endswith("\n"):
                raise ValueError("Incomplete cache line")
            yield json.loads(s)


def source(ds):
    inputs = hypotheses(ROOT / "input" / (ds + ".jsonl"))
    result = {}
    for q in rows(DX / "source" / (ds + ".jsonl")):
        uid = q["id"]
        if set(q) != {"id", "hyp", "preceding", "history"} or uid in result or inputs[uid] != q["hyp"]:
            raise ValueError("Unexpected input")
        prev = q["preceding"]
        if len(prev) > 20 or len(prev) != len(q["history"].splitlines()) or not set(prev) <= result.keys():
            raise ValueError("Non-causal history")
        if ds == "ASRU-test" and prev:
            raise ValueError("No ASRU chapter order")
        sep = "-"
        if prev:
            rec, ix = uid.rsplit(sep, 1)
            if any(p.rsplit(sep, 1)[0] != rec or int(p.rsplit(sep, 1)[1]) >= int(ix) for p in prev):
                raise ValueError("Unrelated or future history")
        result[uid] = q
    if inputs.keys() != result.keys() or len(result) != SIZES[ds]:
        raise ValueError("Incomplete input")
    return result


def editor(q, **kwargs):
    return GroundedPostEditor(
        history=q["history"],
        save_public_prior=True,
        save_chapter_sources=True,
        distinct_excerpts=True,
        edition_retry=True,
        **kwargs,
    )


def request(f):
    for attempt in range(7):
        try:
            return f()
        except PostEditError as exc:
            msg = str(exc)
            if "HTTP 401" in msg or "HTTP 403" in msg or "Missing" in msg or "Refused" in msg:
                raise
            if "HTTP 400" in msg or "content filter" in msg:
                return {"failure": "request_rejected"}
            if attempt >= 2 and any(
                s in msg
                for s in (
                    "Invalid token usage",
                    "Malformed gateway",
                    "Unsupported completion",
                    "Invalid completion",
                )
            ):
                return {"failure": "invalid_response"}
            if attempt == 6:
                raise
            time.sleep(min(60, 2 ** (attempt + 1)))


def call_one(q, old):
    hyp = q["hyp"]
    e = editor(q)
    row = dict(id=q["id"], sha=e.plan_fingerprint(hyp))
    if not hyp.strip():
        return dict(row, draft=None, reused=False, skip="empty")
    direct, check = e._editors()
    previous = old.get(q["id"], {})
    reused = previous.get("sha") == direct.fingerprint(hyp) and bool(previous.get("raw"))
    draft = previous["raw"] if reused else request(lambda: direct.generate(hyp))
    row.update(draft=draft, reused=reused)
    if draft.get("finish") != "stop" or not draft["generated"].strip():
        return dict(row, skip=draft.get("failure") or draft["finish"])
    row["spell"] = request(lambda: check.plan(hyp))
    row["source"] = request(lambda: e._source().plan(hyp))
    return row


def path(ds):
    return DX / "cache" / (ds + ".jsonl")


def plans(ds, data):
    result = {}
    if path(ds).is_file():
        for u, v in zip(data, rows(path(ds))):
            if v["id"] != u or v["sha"] != editor(data[u]).plan_fingerprint(data[u]["hyp"]):
                raise ValueError("Unexpected or stale model response")
            result[u] = v
    return result


def run(ds, workers, limit):
    data = source(ds)
    old = {r["id"]: r for r in rows(ROOT / "draft" / (ds + ".jsonl"))}
    with path(ds).open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen = plans(ds, data)
        queue = list(data)[len(seen) : limit]
        print("start", ds, len(seen), len(queue), time.ctime(), flush=True)
        count = Counter()
        start = time.monotonic()
        with ThreadPoolExecutor(workers) as pool:
            for offset in range(0, len(queue), 64):
                jobs = queue[offset : offset + 64]
                for v in pool.map(lambda u: call_one(data[u], old), jobs):
                    f.write(line(v))
                    count["rows"] += 1
                    count["reused"] += int(v["reused"])
                    for key in ("draft", "spell", "source"):
                        if key == "draft" and v["reused"]:
                            continue
                        row = v.get(key) or {}
                        count.update(
                            {k: row.get(k, 0) for k in ("requests", "input_tokens", "output_tokens")}
                        )
                        if "lookup" in row:
                            count[key] += 1
                        if row.get("failure"):
                            count[row["failure"]] += 1
                    if "skip" in v:
                        count["skip"] += 1
                f.flush()
                print(
                    ds, len(seen) + count["rows"], dict(count), round(time.monotonic() - start, 1), flush=True
                )
        print("complete", ds, len(seen) + count["rows"], len(data), time.ctime(), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.pop("SSLKEYLOGFILE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+", choices=SIZES)
    p.add_argument("--workers", type=int, default=10, choices=range(1, 13))
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    for ds in args.datasets:
        run(ds, args.workers, args.limit)
