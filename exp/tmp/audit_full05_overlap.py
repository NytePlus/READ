# 实验目的：只在冻结结果后重建两套 LS 中的开发位置，检查没有正确候选和被 READ 或 LM 拒选的差异。
# Task            | LS speech | keyword positions | new inference
# private replay  |       22  |                23 |             0
"""Private, post-hoc traces for the demo. No retrieval, gateway call or inference."""

import hashlib
import json
import sys
from collections import Counter

from audit_full05_draft import ROOT, get
from audit_full05_eval import (
    PREVIEW,
    REPORT,
    join,
    occurrence,
    read,
    rows,
    table,
    trace,
    wer,
)

from model.backends.llm_postedit import SOURCE_PROMPT
from model.backends.public_postedit import DRAFT_PROMPT
from model.backends.term_postedit import EN_QUERY, input_hash
from model.probability.bayes05 import context, decode

SYSTEM = ["large-v3", "medium", "nemo", "omni", "flash"]


def opposite(seq, ref, m, pred):
    """Compare only paths that differ from the actual winner in one segment."""
    target = m["target"]
    pos = m["position"]
    words = tuple(target.split())

    def at(text):
        return occurrence(ref, pos, words, wer(text, "en"))

    winner = [s["texts"][s["index"]] for s in seq]
    assert join(winner) == pred
    hit, word = at(pred)
    changes = []
    touches = []
    for i, seg in enumerate(seq):
        j = seg["index"]
        aligned = []
        for k, t in enumerate(seg["texts"]):
            ok, actual = at(join(winner[:i] + [t] + winner[i + 1 :]))
            aligned.append(dict(hit=ok, aligned=actual))
            if ok != hit:
                changes.append((seg["costs"][k] - seg["costs"][j], i, k))
        seg.setdefault("alignments", {})[target] = aligned
        if at(join(winner[:i] + winner[i + 1 :])) != (hit, word):
            touches.append(i)
    index = None
    alternative = None
    read = lm = margin = None
    if changes:
        delta, index, alternative = min(changes)
        seg = seq[index]
        chosen = seg["index"]
        assert delta >= 0
        # Both signs mean incorrect cost minus correct cost.
        wrong, right = (alternative, chosen) if hit else (chosen, alternative)
        read = seg["reads"][wrong] - seg["reads"][right]
        lm = 2.5 * (seg["losses"][wrong] - seg["losses"][right])
        margin = read + lm
        assert abs(margin - (delta if hit else -delta)) < 1e-6
    elif touches:
        index = touches[0]
    else:
        _, mapping = trace(ref, wer(pred, "en"))
        offset = mapping[pos]
        if offset is not None:
            index = next((i for i in range(len(seq)) if len(wer(join(winner[: i + 1]), "en")) > offset), None)
    selected = SYSTEM[seq[index]["index"]] if index is not None else ""
    return dict(
        target=target,
        hit=hit,
        word=word,
        segment=index,
        selected_system=selected,
        competing_system=SYSTEM[alternative] if alternative is not None else "",
        competing=seq[index]["alignments"][target][alternative]["aligned"] if alternative is not None else "",
        read_gap=read,
        lm_gap=lm,
        margin=margin,
    )


def record(ds):
    data, hist = get(ds)
    selected = {r["id"]: r for r in read(PREVIEW / "distinct4.json") if r["id"] in data}
    refid = {r["number"]: u for u, r in selected.items()}
    assert len(refid) == len(selected)

    def items(p):
        return {u: r for u, r in rows(ROOT / p / (ds + ".jsonl")).items() if u in selected}

    post = items("final")
    plan = items("term")
    init = items("draft")

    def shards(p):
        return {
            u: r for u, r in rows(*sorted((ROOT / p).glob(ds + ".*-of-*.jsonl"))).items() if u in selected
        }

    scores = shards("run")
    acoustic = shards("acoustic")
    pending = {r["token"] for r in plan.values() if "token" in r}
    hits = {}
    for p in (ROOT / "web").glob("hits*.jsonl"):
        for r in map(json.loads, p.open()):
            if r["key"] in pending:
                assert r["key"] not in hits
                hits[r["key"]] = r
    assert hits.keys() == pending
    results = []
    public = []
    for u, dev in selected.items():
        row = post[u]
        text = data[u]
        assert text == dev["current"]
        ref = wer(dev["reference"], "en")
        before = hist[u][1]
        assert row["request_sha256"] == input_hash(ds, text, before)
        result = plan[u]
        task = result.get("plan") or {}
        hit = hits.get(result.get("token"), {})
        source = [dict(site=d["site"], title=d["title"]) for d in hit.get("hits", [])]
        draft = (init[u]["raw"] or {}).get("generated", "")
        sc = scores[u]["outputs"]
        a = acoustic[u]
        assert row["texts"] == [a["edited"]]
        parts = a["fifth"] or a["placebo"]
        examples = {}
        for k, limit in [("160", 160), ("full", None)]:
            prompt = context(before, row["public_prior"], limit)
            assert hashlib.sha256(prompt.encode()).hexdigest() == sc[k]["sha"]
            transcript, steps = decode(parts, sc[k]["losses"])
            assert transcript == sc[k]["text"] and [r["index"] for r in steps] == sc[k]["indices"]
            seq = [dict(texts=s["texts"], **t) for s, t in zip(parts, steps, strict=True)]
            markers = [opposite(seq, ref, m, transcript) for m in dev["markers"]]
            examples[k] = dict(
                context=prompt, segments=seq, markers=markers, text=transcript, tokens=sc[k]["tokens"]
            )
            for m in markers:
                public.append(
                    dict(
                        dataset=ds,
                        number=dev["number"],
                        method=k,
                        decision=int("usage" in result),
                        searched=int(bool(hit.get("at"))),
                        evidence=int(bool(row["web_prior"])),
                        **{
                            column: round(value, 6) if isinstance(value, float) else value
                            for column, value in m.items()
                        },
                    )
                )
        results.append(
            dict(
                number=dev["number"],
                history=before,
                initial=draft,
                flash=a["edited"],
                checked="usage" in result,
                web=row["web_status"],
                plan=task.get("lookup"),
                at=hit.get("at", ""),
                pages=source,
                decisionFailed=bool(result.get("usage", {}).get("failure")),
                webPrior=row["web_prior"],
                documents=row["documents"],
                reason=row["reason"],
                integration=bool(row["integration"]),
                examples=examples,
            )
        )
    assert len(results) == {"LS-clean": 12, "LS-other": 10}[ds]
    obj = dict(rows=results, prompts=dict(direct=DRAFT_PROMPT, check=EN_QUERY, cite=SOURCE_PROMPT))
    (REPORT / (ds + "-cases.json")).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    table(REPORT / (ds + "-gaps.csv"), public)
    print(ds, Counter((m["method"], m["hit"], m["searched"]) for m in public))
    print("unknown position", sum(m["segment"] is None for m in public))


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        if ds not in ("LS-clean", "LS-other"):
            raise ValueError(ds)
        record(ds)
