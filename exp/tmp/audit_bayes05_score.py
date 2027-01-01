# 实验目的：在同一组五路和 READ 上仅用 0.5B 计算共享公开证据的段条件代价，独立于带参考的评分阶段。
# Base checkpoint | paths | contexts per snapshot | active gates
# Qwen2-0.5B     |     5 |                    24 | 0
"""Generate conditional losses for public-context Bayes runs. No reference or keyword input."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from eval.postedit import stage_name
from exp.postedit import hypotheses
from exp.postedit_context import contexts
from exp.reflect_table2 import _normalize_for_lm as norm
from exp.reflect_table2 import rows_at
from model.probability.segment_prior import SegmentPrior

SETS = ("first", "second", "third", "fourth", "distinct1", "distinct2", "distinct3", "distinct4")
DS = ("LS-clean", "LS-other", "SPGI-val")
ROOT = Path(os.environ["FIFTH_RUN"])
LIVE = ROOT.parent / "live24"


def inputs(label):
    folder = LIVE / ("rdlive24w" if label in ("fourth", "distinct4") else "rdlive24v") / label
    for ds in DS:
        data = hypotheses(folder / ds / "hyp.jsonl")
        hist = contexts(ds, data, ROOT / "prior" / (ds + ".jsonl"), "prev20")
        records = {r["id"]: r for r in map(json.loads, (folder / (ds + ".jsonl")).read_text().splitlines())}
        segments = rows_at(folder, ds, stage_name("segments", folder, ds))
        assert segments.keys() == data.keys() == records.keys()
        for uid, hyp in data.items():
            seq = segments[uid]["segments"]
            assert all(len(s["reads"]) == len(s["texts"]) == 5 for s in seq)
            yield ds, uid, hyp, hist[uid][1], records[uid]["public_prior"], seq


def templates(history, evidence):
    p, e = norm(history), norm(evidence)
    return {
        "tail": p + "\n" + e + "\n",
        "book": e + "\n",
        "before": e + "\n" + p + "\n",
        "raw": p + "\n" + evidence + "\n",
        "paragraph": p + "\n\n" + e + "\n\n",
        "body": p + "\n" + e + "\n\ntext\n",
        "source": p + "\nsource: " + e + "\ntranscript: ",
        "citation": p + "\n\nreference\n" + e + "\n\npassage\n",
        "short": norm(" ".join(history.split()[-64:])) + "\n" + e + "\n",
        "original": history + "\n" + evidence + "\n",
    }


def prompts(label, uid, hyp, hist, ev, mode):
    if mode == "baseline":
        return templates(hist, ev)
    if mode == "tail":
        return {"tail": templates(hist, ev)["tail"]}
    if mode == "style":
        source = templates(hist, ev)
        variants = {}
        for style in ("title", "upper", "initial"):
            f = style_fn(style)
            variants[style + "-history"] = f(hist) + "\n" + f(ev) + "\n"
            variants[style + "-raw"] = source["original"]
            variants[style + "-book"] = f(ev) + "\n"
        return variants
    from audit_bayes05_variants import variants

    return variants(label, uid, hyp, hist, ev, mode)


def style_fn(style):
    if style == "title":
        return lambda t: norm(t).title()
    if style == "upper":
        return lambda t: norm(t).upper()
    if style == "initial":
        return lambda t: norm(t).capitalize()
    return norm


def run(tag, mode, labels):
    dest = LIVE / tag
    dest.mkdir(exist_ok=True)
    model = SegmentPrior(str(Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B"))
    assert model.model.config.hidden_size == 896
    saved = {}
    for label in labels:
        records = []
        for ds, uid, hyp, hist, ev, seq in inputs(label):
            scores = {}
            hashes = {}
            for name, prompt in prompts(label, uid, hyp, hist, ev, mode).items():
                style = name.split("-")[0] if mode not in ("baseline", "tail") else "lower"
                key = hashlib.sha256(json.dumps([style, prompt, seq], sort_keys=True).encode()).hexdigest()
                if key not in saved:
                    saved[key] = model.losses(prompt, seq, style_fn(style))
                hashes[name] = key
                scores[name] = saved[key]
            records.append(dict(id=uid, scores=scores, digest=hashes))
        assert len(records) == 24
        with (dest / (label + ".jsonl")).open("x") as f:
            f.writelines(json.dumps(r, allow_nan=False) + "\n" for r in records)
        print(label, len(records), len(records[0]["scores"]), "distinct prompts", len(saved), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("mode")
    p.add_argument("labels", nargs="+", choices=SETS)
    a = p.parse_args()
    run(a.tag, a.mode, a.labels)
