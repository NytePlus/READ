# 实验目的：在完全相同的 24 句音频上复用 Table 2 评分器，比较各单句提示的第五路效果。
# 30 prompts x 2 models | Utterance pairs | Control mismatches
# 4-way and placebo     |           1,440 |                  0
"""Rescore every distinct fifth path with the original acoustic and language models."""

import argparse
from collections import defaultdict

import numpy as np
from audit_fifth_base import corpus_dir, language, line, read, rows, sha
from audit_fifth_parse import parse
from audit_fifth_score import Audio, Engine, load_corpus
from audit_short24 import FILE, MODELS, PROMPTS, ROOT, SIZES, checked, cohort, configure, queries_for


def candidates(items, keys, models=MODELS):
    posts = {}
    for key in keys:
        queries = queries_for(items, key)
        for model in models:
            run = configure(model, key)
            raw = checked(run / FILE, queries)
            assert len(raw) == len(queries)
            posts[run] = {}
            for r in items:
                q = r["q"]
                uid = q["id"]
                row, digest = raw[uid]
                text, reason = parse(q["current"], row, language(r["ds"]))
                posts[run][uid] = dict(id=uid, text=text, reason=reason, row_hash=digest)
    return posts


def score(engine, ds, inputs, posts):
    source = ROOT.parent / "base" / (ds + ".jsonl")
    meta = read(source.with_suffix(".meta.json"))
    assert meta["rows_sha"] == sha(source)
    assert meta["binary_sha"] == sha(source.with_suffix(".bin"))
    data = rows(source)
    ids = {u: i for i, u in enumerate(data) if u in inputs}
    assert ids.keys() == inputs.keys()
    assert all(data[u]["hyp"] == inputs[u] for u in ids)
    output = defaultdict(dict)
    count = 0
    with source.with_suffix(".bin").open("rb") as ctx:
        for uid, wav, sr, _ in load_corpus(ds, corpus_dir(ds), exclude_ids=data.keys() - ids.keys()):
            assert uid in ids and sr == 16000
            z = data[uid]
            ctx.seek(z["offset"])
            hist = np.frombuffer(ctx.read(z["size"] * 4), dtype="<i4").tolist()
            assert len(hist) == z["size"]
            audio = Audio(wav, sr)
            # This cache lives for one audio, one fixed history and one set of four sources.
            seen = {}
            for run, per_input in posts.items():
                post = per_input[uid]
                text = post["text"]
                if text not in seen:
                    seen[text] = engine.score(z, post, audio, hist, language(ds), ids[uid] % 151 == 0)
                    count += 1
                result = dict(seen[text], row_hash=post["row_hash"], reason=post["reason"])
                assert uid not in output[run] and result["edited"] == text and result["diag"]["fresh"]
                output[run][uid] = result
    assert output.keys() == posts.keys()
    for run, scores in output.items():
        assert scores.keys() == inputs.keys()
        dest = run / "score" / source.name
        dest.parent.mkdir(exist_ok=True)
        payload = "".join(line(scores[u]) for u in sorted(scores))
        if dest.exists():
            assert dest.read_text() == payload
        else:
            tmp = dest.with_suffix(".part")
            tmp.write_text(payload)
            tmp.replace(dest)
    print("scored", ds, len(inputs), "utterances", count, "unique paths", len(posts), "runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="+", choices=PROMPTS)
    parser.add_argument("--only", choices=MODELS, help="Score one backend independently during tuning")
    args = parser.parse_args()
    items = cohort()
    posts = candidates(items, args.keys, (args.only,) if args.only else MODELS)
    engine = Engine()
    for ds in SIZES:
        inputs = {r["q"]["id"]: r["q"]["current"] for r in items if r["ds"] == ds}
        score(engine, ds, inputs, posts)
