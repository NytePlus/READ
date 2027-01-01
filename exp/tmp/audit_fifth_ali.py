# 实验目的：从近场会议归档恢复四路转写，并逐场核对历史边界和已发布的错误数。
# Dataset              | Meetings | Utterances | MER units | hyp errors | READ errors
# AliMeeting-test-near |       20 |     16,358 |   209,075 |     16,267 |      15,609
"""Adapter for the optional near-field meeting row, stored in eight disjoint shards."""

import hashlib
from functools import lru_cache

from audit_fifth_base import ALI, PARAMS, SYSTEMS, X, read, rows, sha

ARCHIVE = X / "alimeeting"
MANIFEST = ARCHIVE / "data" / (ALI + ".jsonl")
EDITS = ARCHIVE / "results/edits.jsonl"


@lru_cache(maxsize=1)
def evaluation():
    path = ARCHIVE / "results/evaluation.json"
    assert sha(path) == "2ea6f7961dca5bfb9206210b5e6a4c536622a22bcd3fb4eed4ba95917e93c93d"
    report = read(path)
    assert sha(EDITS) == report["edits_sha256"]
    assert report["base"]["fixed"] == "omni"
    return report


@lru_cache(maxsize=1)
def meetings():
    manifest_file = ARCHIVE / "checks/manifest.json"
    plan_file = ARCHIVE / "checks/plan.json"
    plan = read(plan_file)
    assert sha(plan_file) == evaluation()["plan_sha256"]
    assert sha(manifest_file) == plan["manifest_sha256"]
    assert tuple(plan["system_order"]) == SYSTEMS and plan["primary"] == "guard6"
    assert (plan["params"]["hyp"]["lam"], plan["params"]["hyp"]["b"]) == PARAMS
    assert plan["ctx_window"] == 4096 and plan["hyp_stream_weight"] == 1
    spec = read(manifest_file)
    assert sha(MANIFEST) == spec["sha256"] and spec["sr"] == 16000
    manifest = rows(MANIFEST)
    by_id = {}
    for rank, part in spec["shards"].items():
        path = ARCHIVE / "shards" / rank / "data" / MANIFEST.name
        assert sha(path) == part["sha256"]
        shard = rows(path)
        assert len(shard) == part["utterances"] and shard.keys().isdisjoint(by_id)
        for uid, r in shard.items():
            whole = manifest[uid]
            for key in ("start_sample", "end_sample", "meeting", "text"):
                assert r[key] == whole[key]
            for k in ("start", "end"):
                assert round(16000 * r[k]) == r[k + "_sample"] == round(16000 * whole[k])
            assert r["meeting"] in part["meetings"]
            assert (path.parent / r["audio"]).resolve() == (MANIFEST.parent / whole["audio"]).resolve()
            by_id[uid] = (r["meeting"], r["start_sample"], r["end_sample"], rank)
    assert by_id.keys() == manifest.keys() and len(by_id) == spec["utterances"] == 16358
    assert len({t[0] for t in by_id.values()}) == 20
    return by_id


def load_shards():
    records = meetings()
    segments, scores, originals = {}, {}, [{} for _ in SYSTEMS]
    for rank, hashes in evaluation()["raw_sha256"].items():
        root = ARCHIVE / "shards" / rank
        folder = root / "predictions" / ALI
        fs = {k: folder / (k + "_zh.0-of-1.jsonl") for k in SYSTEMS}
        fs["segments"] = folder / "segments_mer_zh.0-of-1.jsonl"
        fs["hyp"] = root / "cache/hyp" / (ALI + ".json")
        assert all(sha(p) == hashes[k] for k, p in fs.items())
        s = rows(fs["segments"])
        lm = read(fs["hyp"])
        assert s.keys() == lm.keys() == {u for u, r in records.items() if r[3] == rank}
        segments.update(s)
        scores.update(lm)
        for sys, dest in zip(SYSTEMS, originals, strict=True):
            source = rows(fs[sys])
            assert source.keys() == s.keys()
            dest.update({u: r["texts"][0] for u, r in source.items()})
    assert segments.keys() == records.keys()
    return segments, scores, originals


def check_context(file):
    # The archive stores independent history digests for eight groups of whole meetings.
    streams = {key: hashlib.sha256() for key in evaluation()["raw_sha256"]}
    with file.with_suffix(".bin").open("rb") as contexts:
        for uid, r in rows(file.with_suffix(".part")).items():
            assert contexts.tell() == r["offset"]
            buf = contexts.read(4 * r["size"])
            assert len(buf) == 4 * r["size"]
            streams[meetings()[uid][3]].update(uid.encode() + b"\0" + buf + b"\xff")
        assert not contexts.read(1)
    for rank, digest in streams.items():
        checks = read(ARCHIVE / "shards" / rank / "checks/hyp.json")
        assert (
            checks["actual_context_checked"] and checks["sha256"] == evaluation()["raw_sha256"][rank]["hyp"]
        )
        assert checks["history_sha256"] == digest.hexdigest(), rank


def controls():
    evaluation()
    out = {}
    for uid, row in rows(EDITS).items():
        mer = row["MER"]
        out[uid] = {
            "units": mer["units"],
            "errors": {"hyp.guard6": mer["errors"]["hyp_guard6"], "read": mer["errors"]["read"]},
        }
    return out


def published_errors():
    systems = evaluation()["scores"]["MER"]["systems"]
    return {**{s: systems[s]["errors"] for s in SYSTEMS}, "br": systems["read"]["errors"]}
