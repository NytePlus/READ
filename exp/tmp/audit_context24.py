# 实验目的：按数据集的章节与通话顺序隔离真实前文，排除全部 24 个待评测位置。
# Prior-only projection | LS-clean | LS-other | SPGI-val | Total
# Unique rows          |       81 |      104 |       29 |   214
"""Build history offline before generation. Only this setup step opens the dataset."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))
from postedit_context import WINDOWS, contexts, position, validate_line

CORPUS_SHA = {
    "LS-clean": "bffbe95e2080701889b76f766615e4aacf0accedf0bf3b405e143c544c386aed",
    "LS-other": "82cfb68a5efcd6ae757d06961829666593af0a48c6bfba85c5a47679f6f0f542",
    "SPGI-val": "01d06e2b0bcc1cc32405fa38ad9d109dd8267273141a09e788d88704d3d49ed9",
}
PRIOR_SHA = {
    "LS-clean": "08fb8a660ad215c8301eb7115d2e40ce82abd865889a0d92b2b70e0faa96451d",
    "LS-other": "590b89ca6889dbf7f03dce3401c312206b199c9ee8aa3d0c1aac4e65f487d734",
    "SPGI-val": "ca48f312bfd18eb36d30cec04420d6c2de7a3ee3d78230f8d307411cfe1ef040",
}
ID = re.compile(rb'"id"\s*:\s*"([a-zA-Z0-9_.-]+)"')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(dataset, src, targets):
    if digest(src) != CORPUS_SHA[dataset]:
        raise ValueError("Unexpected manifest")
    held = {position(dataset, u) for u in targets}
    latest = {}
    for group, idx in held:
        latest[group] = max(idx, latest.get(group, -1))
    found = set()
    previous = {}
    with src.open("rb") as f:
        for raw in f:
            match = ID.search(raw)
            if not match:
                raise ValueError("No row ID")
            uid = match[1].decode("ascii")
            group, idx = position(dataset, uid)
            if dataset.startswith("LS-") and previous.get(group, -1) >= idx:
                raise ValueError("Manifest order mismatch")
            previous[group] = idx
            # Check IDs before decoding any evaluated transcript or unrelated text.
            if (group, idx) in held:
                found.add(uid)
                continue
            if idx >= latest.get(group, -1):
                continue
            row = json.loads(raw)
            assert row["id"] == uid
            validate_line(row["text"])
            yield dict(id=uid, text=row["text"])
    assert found == set(targets)


def load_history(root, items, key):
    history = {}
    for ds in CORPUS_SHA:
        path = root / "prior" / (ds + ".jsonl")
        if digest(path) != PRIOR_SHA[ds]:
            raise ValueError("Prior projection changed")
        hyps = {r["q"]["id"]: r["q"]["current"] for r in items if r["ds"] == ds}
        history.update(contexts(ds, hyps, path, key))
    assert len(history) == len(items) == 24
    return history


def prepare(root, items, data):
    base = root / "prior"
    base.mkdir(parents=True, exist_ok=True)
    for ds in CORPUS_SHA:
        targets = {r["q"]["id"] for r in items if r["ds"] == ds}
        path = base / (ds + ".jsonl")
        rows = list(extract(ds, data / path.name, targets))
        payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
        if path.exists():
            assert path.read_text() == payload
        else:
            path.write_text(payload)
        print(ds, len(rows), digest(path))
    if PRIOR_SHA:
        for key in WINDOWS:
            history = load_history(root, items, key)
            counts = [len(ids) for ids, _ in history.values()]
            print(key, "nonempty", sum(bool(n) for n in counts), "total", sum(counts), "max", max(counts))


if __name__ == "__main__":
    from audit_short24 import ROOT, cohort

    os.umask(0o077)
    if not __debug__ or "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ:
        sys.exit("Use an offline session with assertions enabled")
    prepare(ROOT, cohort(), Path(os.environ["R"]) / "data")
