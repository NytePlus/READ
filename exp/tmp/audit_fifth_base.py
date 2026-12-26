# 实验目的：按 Table 2 无偏 hyp 的固定参数重建四路输出和因果历史，向第五路只提供假设文本。
# Dataset   LS-clean   LS-other   TEDLIUM3-test   SWBD-Hub5   ASRU-test   TALCS-test   SPGI-val   AliMeeting
# WER/MER %    1.52       3.14            3.04        7.71        7.17         8.84       3.17         7.78
"""Run with the Table 2 extension environment sourced. All input caches are read-only."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

import editdistance
import numpy as np
from utils.normalizer import lm, wer

R, W, X, RUN = (Path(os.environ[n]) for n in ("R", "W", "X", "FIFTH_RUN"))
BASE = X / "all-dev/table2-fixed-lambda-capped"
REP = X / "all-dev/repetition-overlength-dev/eval"
LM = R / ".worktrees/table2-unordered/weights/Qwen2-0.5B"
SYSTEMS = ("large-v3", "medium", "nemo", "omni")
ALI = "AliMeeting-test-near"
TESTS = ("LS-clean", "LS-other", "TEDLIUM3-test", "SWBD-Hub5", "ASRU-test", "TALCS-test", "SPGI-val", ALI)
MIX = ("ASRU-test", "TALCS-test", ALI)
LOCK = "c7ecf25278af85f31e0e4748fa5430cdcdb23d9aecacde68fd1b716c1ea9670f"
PARAMS = (0.63, 4.5)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(*paths):
    result = {}
    for path in paths:
        with path.open() as f:
            for r in map(json.loads, f):
                assert r["id"] not in result, (r["id"], path)
                result[r["id"]] = r
    assert result
    return result


def line(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def language(ds):
    return "zh-en" if ds in MIX else "en"


def corpus_dir(ds):
    return X / "alimeeting/data" if ds == ALI else R / "data"


def paired_path(ds):
    return X / "alimeeting/results/edits.jsonl" if ds == ALI else REP / (ds + ".paired.jsonl")


def error_controls(ds):
    if ds == ALI:
        from audit_fifth_ali import controls

        return controls()
    return rows(paired_path(ds))


def data_root(ds):
    return X / "language-routing/asru-zh" if ds == "ASRU-test" else X


def lm_path(ds):
    if ds.startswith(("LS-", "TEDLIUM3-")):
        return W / "exp/results/main-qwen2-05b-aligned-ctx4096-hyp" / (ds + ".json")
    mode = "no" if ds == "ASRU-test" else "hyp"
    return data_root(ds) / "cache" / mode / (ds + ".json")


def join(texts):
    return " ".join(filter(None, texts))


def stream(entry):
    def choice(arr):
        pairs, norms, scores = arr
        return min((r + scores.get(n, (0.0, 1))[0], r, t, n) for (r, t), n in zip(pairs, norms, strict=True))[
            -1
        ]

    return join(choice(s) for s in entry)


def order(ds, uid):
    if ds == ALI:
        from audit_fifth_ali import meetings

        return meetings()[uid][:3]
    if ds == "ASRU-test":
        return uid, 0, 0
    if ds == "SWBD-Hub5":
        a, call, _, start, end = uid.split("_")
        return a + "_" + call, int(start), int(end)
    group, ix = uid.rsplit("_" if ds == "TALCS-test" else "-", 1)
    return group, int(ix), int(ix)


def by_recording(ds, ids):
    grouped = defaultdict(list)
    for uid in ids:
        key, t, end = order(ds, uid)
        grouped[key].append((t, end, uid))
    for key, utterances in sorted(grouped.items()):
        yield key, sorted(utterances)


def chapter_index(path):
    """Match the frozen LibriSpeech ordering using only CHAPTERS.TXT metadata.

    Use earlier chapters of this exact recording project. Also allow unambiguous
    earlier numbered volumes of this book. Never read a chapter's transcript.
    """
    pattern = re.compile(r"\b(?:vol(?:ume)?|book|part)\.?\s*(\d+)([a-z])?\b", re.I)
    chapters = {}
    projects = defaultdict(list)
    volumes = defaultdict(lambda: defaultdict(set))
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        fields = [s.strip() for s in raw.split("|")]
        if raw.startswith(";") or len(fields) < 8:
            continue
        cid, _, _, _, project, book, _, title = fields[:8]
        match = pattern.search(title)
        vol = (int(match[1]), (match[2] or "").lower()) if match else None
        chapters[cid] = book, project, vol
        projects[project].append(cid)
        if vol is not None:
            volumes[book][vol].add(project)
    for ids in projects.values():
        ids.sort(key=int)

    def prior(chapter):
        book, project, volume = chapters[chapter]
        ids = []
        if volume is not None:
            for key, owners in sorted(volumes[book].items()):
                if key < volume and len(owners) == 1:
                    ids.extend(projects[next(iter(owners))])
        ids.extend(cid for cid in projects[project] if int(cid) < int(chapter))
        assert len(set(ids)) == len(ids)
        assert all(chapters[cid][0] == book and cid != chapter for cid in ids)
        return ids

    return prior


@lru_cache(1)
def book_data():
    prior_ids = chapter_index(R / "data/LibriSpeech/CHAPTERS.TXT")
    data = defaultdict(dict)
    prior = W / "exp/results/train_prior_reflect/prior_hyp_main_qwen2-05b_4096.jsonl"
    assert sha(prior) == read(X / "metrics/control-coverage.json")["sources"][str(prior.relative_to(R))]
    for row in rows(prior).values():
        data[str(row["chap_id"])][row["id"]] = row["text"]
    for ds in ("LS-clean", "LS-other", "LS-dev-clean", "LS-dev-other"):
        for uid, entry in read(lm_path(ds)).items():
            chapter = uid.split("-")[1]
            assert uid not in data[chapter]
            data[chapter][uid] = stream(entry)
    return prior_ids, {k: [line for _, line in sorted(v.items()) if line] for k, v in data.items()}


def previous_chapters(chapter, tok):
    prior_ids, data = book_data()
    history = []
    for cid in reversed(prior_ids(chapter)):
        if data.get(cid):
            ids = tok.encode("\n".join(data[cid]) + "\n", add_special_tokens=False)
            history = ids + history
            if len(history) >= 4096:
                break
    return history[-4096:]


@lru_cache(maxsize=150000)
def lengths(text, lang):
    """Count metric units and the largest exact tandem repeat beyond two copies."""
    words = tuple(x for x in wer(text, lang) if x != ".")
    n = len(words)
    surplus = 0
    for w in range(1, min(8, n // 3) + 1):
        run = 0
        for j in range(w, n):
            run = run + 1 if words[j] == words[j - w] else 0
            if run >= 2 * w:
                surplus = max(surplus, (run // w - 1) * w)
    return n, surplus


def costs(texts, reads, losses, lang, *, freeze_cap=False, guard=True):
    """Extend the locked guard6 rule symmetrically. No system bias or vote bonus."""
    assert len(texts) == len(reads) == len(losses) in (4, 5)
    assert all(math.isfinite(x) and x >= 0 for x in (*reads, *losses))
    weight, reward = PARAMS
    sizes = [lengths(t, lang) for t in texts]
    corrected = [n - r if guard and r >= 6 else n for n, r in sizes]
    cap = median(corrected[:4] if freeze_cap else corrected)
    scores = []
    for (n, r), a, l in zip(sizes, reads, losses, strict=True):
        cost = a + weight * (l - reward * min(n, cap))
        if guard and r >= 6:
            cost += weight * reward * max(0, n - cap)
        scores.append(cost)
    return scores


def pick(seg, nll, lang, **kwargs):
    ts, rs = seg["texts"], seg["reads"]
    v = costs(ts, rs, nll, lang, **kwargs)
    return min(range(len(v)), key=lambda i: (v[i], rs[i], ts[i]))


def load_inputs(ds):
    if ds == ALI:
        from audit_fifth_ali import load_shards

        return load_shards()
    known = read(BASE / "summary" / (ds + ".json"))
    assert sha(BASE / "params.lock.json") == LOCK == known["lock_sha"]
    assert tuple(known["params"]["hyp"]) == PARAMS
    src = data_root(ds) / "data" / ds
    paths = sorted(src.glob("segments_mer.*.jsonl" if ds in MIX else "segments.*.jsonl"))
    assert {f.name: sha(f) for f in paths} == known["segment_hashes"]
    assert sha(lm_path(ds)) == known["lm_hashes"]["hyp"]
    segments, scores = rows(*paths), read(lm_path(ds))
    originals = [
        {uid: z["texts"][0] for uid, z in rows(*sorted(src.glob(s + ".*.jsonl"))).items()} for s in SYSTEMS
    ]
    assert all(d.keys() == segments.keys() for d in [*originals, scores])
    return segments, scores, originals


def verify_history(ds, digest):
    if ds in TESTS[:3]:
        report = read(X / "metrics/control-coverage.json")["splits"][ds]["hyp"]
    else:
        mode = "no" if ds == "ASRU-test" else "hyp"
        report = read(X / "metrics" / (ds + ".history.json"))["checks"][mode]
    assert report["context_sha256"] == digest, (ds, report["context_sha256"], digest)


def prepare(ds, tok):
    assert ds in TESTS
    lang = language(ds)
    print("loading", ds)
    segments, scores, originals = load_inputs(ds)
    dest = RUN / "base" / (ds + ".jsonl")
    prompts = RUN / "prompt" / dest.name
    binary = dest.with_suffix(".bin")
    h = hashlib.sha256()
    stats = Counter()
    with (
        dest.with_suffix(".part").open("w") as save_row,
        binary.open("wb") as ctx,
        prompts.with_suffix(".part").open("w") as send,
    ):
        for rec, group in by_recording(ds, segments):
            prior = previous_chapters(rec.split("-")[1], tok) if ds.startswith("LS-") else []
            hist = []
            for start, end, uid in group:
                win = (prior + [token for finish, ids in hist if finish <= start for token in ids])[-4096:]
                raw = np.asarray(win, dtype="<i4").tobytes()
                h.update(uid.encode() + b"\0" + raw + b"\xff")
                pos = ctx.tell()
                ctx.write(raw)
                base = [z[uid] for z in originals]
                parts, cap, losses = [], [], []
                for s, (pairs, norms, vals) in zip(segments[uid]["segments"], scores[uid], strict=True):
                    ts = s["texts"]
                    assert len(ts) == 4 and set(ts) == {p[1] for p in pairs}
                    assert [lm(p[1], lang) for p in pairs] == norms
                    assert set(norms) == vals.keys() if vals else len(set(norms)) == 1
                    nll = [vals[lm(t, lang)][0] if vals else 0.0 for t in ts]
                    losses.append(nll)
                    parts.append(ts[pick(s, nll, lang)])
                    cap.append(ts[pick(s, nll, lang, guard=False)])
                hyp = join(parts)
                cand = dict(
                    id=uid,
                    hyp=hyp,
                    cap=join(cap),
                    sources=base,
                    offset=pos,
                    size=len(win),
                    losses=losses,
                    segments=segments[uid]["segments"],
                )
                save_row.write(line(cand))
                # Feed only older ASR text. A partial first word is discarded if truncated.
                past = tok.decode(win, skip_special_tokens=True)
                if len(past) > 1200:
                    past = past[-1200:]
                    past = past.partition("\n")[2] or past
                send.write(line(dict(id=uid, history=past.strip(), current=hyp)))
                stats.update(
                    utts=1,
                    overlap=int(hyp in base),
                    history=int(bool(win)),
                    characters=len(hyp),
                    different=int(hyp != cand["cap"]),
                )
                old = stream(scores[uid])
                if old:
                    hist.append((end, tok.encode(old + "\n", add_special_tokens=False)))
                if stats["utts"] % 4000 == 0:
                    print(ds, stats["utts"])
    print("history", ds, h.hexdigest(), dict(stats))
    if ds == ALI:
        from audit_fifth_ali import check_context

        check_context(dest)
    else:
        verify_history(ds, h.hexdigest())
    dest.with_suffix(".part").replace(dest)
    # Verify against frozen per-utterance results. No label enters either model.
    controls = error_controls(ds)
    prev = controls if ds == ALI else rows(BASE / "pred" / dest.name)
    refs = rows(corpus_dir(ds) / dest.name)
    assert prev.keys() == refs.keys() == controls.keys() == segments.keys()
    with dest.open() as src:
        for z in map(json.loads, src):
            uid = z["id"]
            truth = wer(refs[uid]["text"], lang)
            if ds != ALI:
                assert z["cap"] == prev[uid]["hyp"]["cap_hyp"]
            err = editdistance.eval(truth, wer(z["hyp"], lang))
            assert err == controls[uid]["errors"]["hyp.guard6"], (uid, err)
            assert len(truth) == prev[uid]["units"]
            stats.update(units=len(truth), errors=err)
    assert stats["utts"] == len(refs)
    prompts.with_suffix(".part").replace(prompts)
    save(
        RUN / "base" / (ds + ".meta.json"),
        dict(
            counts=stats,
            ctx_sha=h.hexdigest(),
            prompts_sha=sha(prompts),
            rows_sha=sha(dest),
            binary_sha=sha(binary),
            output_sha=sha(paired_path(ds)),
        ),
    )
    print("verified", ds, dict(stats))


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(LM, local_files_only=True)
    for dataset in sys.argv[1:]:
        prepare(dataset, tokenizer)
