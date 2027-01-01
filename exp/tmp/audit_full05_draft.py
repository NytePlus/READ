# 实验目的：将全量四路输出投影成无参考转写并逐句缓存唯一的 Flash 初稿，供所有截断长度共用。
# Total  | normal stop | length | HTTP 400 | invalid usage | empty input
# 36,711 |      36,612 |     61 |       10 |            11 |          17
"""Keep key-bearing requests on the cluster. Never log text, keys, URLs or raw responses."""

import argparse
import fcntl
import hashlib
import json
import os
import resource
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from exp.postedit import hypotheses
from exp.postedit_context import causal_history
from model.backends.llm_postedit import DeepSeekPostEditor, PostEditError
from model.backends.public_postedit import DRAFT_PROMPT

ROOT = Path(os.environ["FULL05"])
SIZES = {"LS-clean": 2620, "LS-other": 2939, "ASRU-test": 16152, "TALCS-test": 15000}


def line(d):
    return json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def project(ds):
    src = ROOT.parent / "base" / (ds + ".jsonl")
    if (
        hashlib.sha256(src.read_bytes()).hexdigest()
        != json.loads(src.with_suffix(".meta.json").read_bytes())["rows_sha"]
    ):
        raise ValueError("Unrecognized release")
    data = "".join(
        line(dict(id=r["id"], hyp=r["hyp"])) for r in map(json.loads, src.read_text().splitlines())
    )
    dest = ROOT / "input" / (ds + ".jsonl")
    if not dest.exists():
        with dest.open("x") as f:
            f.write(data)
    if dest.read_text() != data or len(hypotheses(dest)) != SIZES[ds]:
        raise ValueError("Invalid input projection")


def get(ds):
    data = hypotheses(ROOT / "input" / (ds + ".jsonl"))
    return data, causal_history(ds, data)


def editor(history):
    return DeepSeekPostEditor(history=history, system_prompt=DRAFT_PROMPT)


def run(ds, workers, limit):
    data, history = get(ds)
    dest = ROOT / "draft" / (ds + ".jsonl")
    with dest.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.seek(0)
        seen = set()
        for row in map(json.loads, f):
            u = row["id"]
            if u in seen or row["sha"] != editor(history[u][1]).fingerprint(data[u]):
                raise ValueError("Stale or duplicate response")
            seen.add(u)

        def call(u):
            e = editor(history[u][1])
            for i in range(5):
                try:
                    raw = e.generate(data[u]) if data[u].strip() else None
                    return dict(id=u, sha=e.fingerprint(data[u]), raw=raw)
                except PostEditError as exc:
                    if "HTTP 400" in str(exc):
                        return dict(id=u, sha=e.fingerprint(data[u]), raw=None, failure="bad_request")
                    if "Invalid token usage" in str(exc) and i >= 1:
                        return dict(id=u, sha=e.fingerprint(data[u]), raw=None, failure="invalid_usage")
                    print("retry", ds, i, str(exc)[:80], flush=True)
                    if "401" in str(exc) or "403" in str(exc) or "Missing" in str(exc):
                        raise
                    time.sleep(2 ** (i + 1))
            return None

        todo = [u for u in data if u not in seen][:limit]
        stats = Counter()
        print("start", ds, len(seen), len(todo), time.ctime())
        start = time.monotonic()
        with ThreadPoolExecutor(workers) as pool:
            for j in range(0, len(todo), 32):
                for row in pool.map(call, todo[j : j + 32]):
                    if row is None:
                        stats["failed"] += 1
                        continue
                    f.write(line(row))
                    seen.add(row["id"])
                    if row.get("failure"):
                        stats[row["failure"]] += 1
                    raw = row["raw"] or {}
                    stats.update({k: raw.get(k, 0) for k in ("input_tokens", "output_tokens", "requests")})
                f.flush()
                if j % 256 == 0:
                    print(ds, len(seen), dict(stats), round(time.monotonic() - start, 1))
                if stats["failed"] >= 12:
                    raise RuntimeError("Multiple persistent failures, resume once the provider is available")
        print("done", ds, len(seen), len(data), dict(stats), time.ctime())
        if limit is None and len(seen) != len(data):
            raise RuntimeError("Incomplete draft cache")


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.pop("SSLKEYLOGFILE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["project", "generate"])
    p.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    p.add_argument("--limit", type=int)
    p.add_argument("--datasets", nargs="+", choices=SIZES)
    args = p.parse_args()
    for ds in args.datasets or SIZES:
        if args.mode == "project":
            project(ds)
            print(ds, "ready")
        else:
            run(ds, args.workers, args.limit)
