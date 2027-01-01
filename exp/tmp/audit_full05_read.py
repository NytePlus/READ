# 实验目的：在相同的音频和同一 GPU 上同步重算四路与加入 Flash 的五路分段及声学代价。
# Paths | input sources | references | eligibility gates
# 4 + 5 |   4 ASR + 1 Flash |       0 | 0
"""Reproduce four and five acoustic alignments. Use the existing Table 2 replay engine."""

import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from audit_fifth_base import RUN, corpus_dir, language, line, read, rows, sha
from audit_fifth_score import Audio, Engine, load_corpus

ROOT = Path(os.environ["FULL05"])


def run(engine, ds, rank=0, parts=1):
    base = RUN / "base" / (ds + ".jsonl")
    manifest = read(base.with_suffix(".meta.json"))
    if sha(base) != manifest["rows_sha"] or sha(base.with_suffix(".bin")) != manifest["binary_sha"]:
        raise ValueError("Wrong 4-way archive")
    data = rows(base)
    candidate = ROOT / "final" / (ds + ".jsonl")
    chosen = rows(candidate)
    inputs = rows(ROOT / "input" / (ds + ".jsonl"))
    if data.keys() != chosen.keys() or data.keys() != inputs.keys() or not 0 <= rank < parts:
        raise ValueError("Incomplete inputs or invalid shard")
    ids = {u: i for i, u in enumerate(data) if i % parts == rank}
    digest = sha(candidate)
    path = ROOT / "acoustic" / f"{ds}.{rank}-of-{parts}.jsonl"
    start = time.monotonic()
    with base.with_suffix(".bin").open("rb") as ctx, path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.seek(0)
        seen = set()
        for row in map(json.loads, f):
            u = row["id"]
            if (
                u in seen
                or u not in ids
                or row["row_hash"] != digest
                or row["edited"] != chosen[u]["texts"][0]
            ):
                raise ValueError("Stale audio cache")
            seen.add(u)
        todo = ids.keys() - seen
        for u, wav, sr, _ in load_corpus(ds, corpus_dir(ds), exclude_ids=data.keys() - todo):
            assert u in todo and u not in seen and sr == 16000
            z = data[u]
            assert z["hyp"] == inputs[u]["hyp"] and len(z["sources"]) == 4
            ctx.seek(z["offset"])
            prev = np.frombuffer(ctx.read(z["size"] * 4), dtype="<i4").tolist()
            assert len(prev) == z["size"]
            q = chosen[u]
            post = dict(row_hash=digest, reason=q["reason"], text=q["texts"][0])
            result = engine.score(z, post, Audio(wav, sr), prev, language(ds), False)
            assert all(len(s["texts"]) == 5 for s in result["fifth"] or result["placebo"])
            f.write(line(result))
            seen.add(u)
            if len(seen) in (1, 10) or len(seen) % 250 == 0:
                f.flush()
                print(ds, rank, len(seen), len(ids), round(time.monotonic() - start, 1))
        if seen != ids.keys():
            raise ValueError("Incomplete audio coverage")
        print("done", ds, rank, len(ids), digest)


if __name__ == "__main__":
    run(Engine(), sys.argv[1], *map(int, sys.argv[2:]))
