# 实验目的：合并一次 Flash 工具核实结果和离线训练集检索，仅在所有输入齐备后发布第五路。
# Frozen | changed | fallback | web evidence | effective tool updates
# 36,711 |  14,003 |      655 |          530 |                    148
import fcntl
import os
import resource
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_full05_draft import ROOT, SIZES, get, line
from audit_full05_plan import draft, guarded, records

from model.backends.live_search import SEARCH_ID
from model.backends.term_postedit import assemble, identifier


def unique(path):
    rows = {}
    for r in records(path):
        if r["id"] in rows:
            raise ValueError("Duplicate ID")
        rows[r["id"]] = r
    return rows


def run(ds, web):
    data, hist = get(ds)
    src = draft(ds, data, hist)
    local = unique(ROOT / "prior" / (ds + ".jsonl"))
    plans = unique(ROOT / "term" / (ds + ".jsonl"))
    if (
        data.keys() != src.keys()
        or data.keys() != plans.keys()
        or data.keys() != local.keys()
        or len(data) != SIZES[ds]
    ):
        raise ValueError("Incomplete inputs")

    def make(u):
        text, reason, raw, sha = src[u]
        plan = plans[u]
        if sha != plan["sha"]:
            raise ValueError("Draft changed")
        response = web[plan["token"]] if "token" in plan else None
        args = (ds, data[u], hist[u][1], raw, text, reason, local[u]["docs"], plan.get("plan"), response)
        key = identifier(line(args))
        if u in cached:
            if cached[u]["inputs"] != key:
                raise ValueError("Input changed")
            return cached[u]
        return dict(id=u, inputs=key, **assemble(*args, guarded))

    dest = ROOT / "final" / (ds + ".jsonl")
    tmp = dest.with_suffix(".part")
    if dest.exists():
        raise FileExistsError(dest)
    with tmp.open("a+") as f, ThreadPoolExecutor(3) as pool:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cached = unique(tmp)
        if not cached.keys() <= data.keys():
            raise ValueError("Unexpected ID")
        counter = Counter()
        for row in pool.map(make, data):
            counter.update([row["web_status"], row["reason"]])
            if row["id"] not in cached:
                f.write(line(row))
                if row["web_status"] != "not_requested":
                    f.flush()
        f.flush()
    if unique(tmp).keys() != data.keys():
        raise ValueError("Incomplete candidates")
    tmp.rename(dest)
    print(ds, len(data), counter)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.pop("SSLKEYLOGFILE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    hits = {}
    for f in sorted((ROOT / "web").glob("hits*.jsonl")):
        for r in records(f):
            if r["key"] in hits or r["provider"] != SEARCH_ID:
                raise ValueError("Stale search cache")
            hits[r["key"]] = r
    for ds in sys.argv[1:]:
        if ds not in SIZES:
            raise ValueError("Unknown dataset")
        run(ds, hits)
