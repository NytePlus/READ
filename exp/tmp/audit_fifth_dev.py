# 实验目的：在四套独立开发集各取 128 句，比较三套提示的格式回退和直接纠错错误数。
# Prompt | Inputs | Fallback | Errors as generated | Errors after parsing
# Source |    512 |        - |                 481 |                  481
# A      |    512 |      127 |              13,026 |                1,369
# B      |    512 |       53 |               2,926 |                1,249
# C      |    512 |        5 |                 652 |                  603
"""Paired diagnostic. The text generator sees only the prompt projection."""

import hashlib
import sys
from collections import Counter

import editdistance
from audit_fifth_base import (
    RUN,
    R,
    X,
    by_recording,
    join,
    line,
    pick,
    read,
    rows,
    save,
    stream,
)
from audit_fifth_generate import hash_prompt
from audit_fifth_parse import parse
from utils.normalizer import lm, wer

V = X / "all-dev"
SETS = {
    "LS-dev-clean": "LS-clean",
    "LS-dev-other": "LS-other",
    "ASRU-dev": "ASRU-test",
    "TALCS-dev": "TALCS-test",
}


def lang(ds):
    return "en" if ds.startswith("LS-") else "zh-en"


def prepare(ds):
    mix = lang(ds) == "zh-en"
    folder = (V / "predictions" if mix else X / "data") / ds
    pat = "segments_mer_zh.*-of-*.jsonl" if mix else "segments.*-of-*.jsonl"
    segs = rows(*sorted(folder.glob(pat)))
    scores = read(V / "cache" / ("no" if ds == "ASRU-dev" else "hyp") / (ds + ".json"))
    assert segs.keys() == scores.keys()
    # Same sample for all templates, independent of error, edit status, or lexical content.
    subset = set(sorted(scores, key=lambda u: hashlib.sha256(("dev-v1:" + u).encode()).digest())[:128])
    dest = RUN / "prompt" / (ds + ".jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as out:
        for _, group in by_recording(SETS[ds], segs):
            past = ""
            for _, _, uid in group:
                if uid in subset:
                    chosen = []
                    for s, (_, _, cache) in zip(segs[uid]["segments"], scores[uid], strict=True):
                        ts = s["texts"]
                        losses = [cache[lm(t, lang(ds))][0] if cache else 0.0 for t in ts]
                        chosen.append(ts[pick(s, losses, lang(ds))])
                    out.write(line(dict(id=uid, current=join(chosen), history=past.strip())))
                prev = stream(scores[uid])
                if prev:
                    past += prev + "\n"
                    if len(past) > 1200:
                        past = past[-1200:]
                        past = past.partition("\n")[2] or past
    qs = rows(dest)
    assert qs.keys() == subset
    print(ds, len(qs), "with history", sum(bool(q["history"]) for q in qs.values()))


def report(ds):
    truth = rows((R if lang(ds) == "en" else V) / "data" / (ds + ".jsonl"))
    qs, answers = rows(RUN / "prompt" / (ds + ".jsonl")), rows(RUN / "hyp" / (ds + ".0-of-1.jsonl"))
    assert qs.keys() == answers.keys() and len(qs) == 128
    c = Counter()
    for uid, q in qs.items():
        raw, hyp = answers[uid], q["current"]
        assert raw["hash"] == hash_prompt(q)
        ref = wer(truth[uid]["text"], lang(ds))
        text, reason = parse(hyp, raw, lang(ds))
        old = editdistance.eval(ref, wer(hyp, lang(ds)))
        new = editdistance.eval(ref, wer(text, lang(ds)))
        c.update(
            n=1,
            units=len(ref),
            original=old,
            post=new,
            raw=editdistance.eval(ref, wer(raw["generated"], lang(ds))),
            fallback=int(reason not in {"same", "edit"}),
            better=int(new < old),
            worse=int(new > old),
            tokens=raw["output_tokens"],
        )
        c[reason] += 1
    print(ds, dict(c))
    return c


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        for name in SETS:
            prepare(name)
    elif sys.argv[1:] == ["report"]:
        results = {name: report(name) for name in SETS}
        save(RUN / "report/dev.json", results)
    else:
        raise SystemExit("usage: audit_fifth_dev.py prepare|report")
