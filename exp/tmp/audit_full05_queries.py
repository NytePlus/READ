# 实验目的：将分离的公开词组传送给无密钥的搜索客户端，重复查询使用相同缓存，禁止传输句子和样本 ID。
# Exported fields | source utterances | API keys | references
# query, digest   |                 0 |        0 | 0
"""Offline model side. The public lookup client sees one validated query per key."""

import argparse
import os

from audit_full05_draft import ROOT, SIZES, get, line
from audit_full05_plan import draft, records

from model.backends.term_postedit import approved, identifier


def tasks(ds):
    data, hist = get(ds)
    texts = draft(ds, data, hist)
    lang = "en" if ds.startswith("LS-") else "zh-en"
    for row in records(ROOT / "term" / (ds + ".jsonl")):
        if "plan" not in row:
            continue
        u = row["id"]
        if row["sha"] != texts[u][-1]:
            raise ValueError("Mismatched tool input")
        q = approved(data[u], texts[u][0], lang, hist[u][1], row["plan"])
        if not q or row["token"] != identifier(q):
            raise ValueError("Unverified query")
        yield identifier(q), q


def export(tag, datasets):
    base = ROOT / "web"
    sent = {r["key"] for p in base.glob("terms*.jsonl") for r in records(p)}
    fresh = {}
    for ds in datasets:
        batch = dict(tasks(ds))
        print(ds, len(batch), "queries")
        fresh.update({k: q for k, q in batch.items() if k not in sent})
    print("new", len(fresh))
    with (base / f"terms{tag}.jsonl").open("x") as f:
        for k, q in fresh.items():
            f.write(line(dict(key=k, query=q)))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("tag", type=int)
    p.add_argument("datasets", nargs="+", choices=SIZES)
    a = p.parse_args()
    export(a.tag, a.datasets)
