# 实验目的：固定原分段和音频，比较原 READ、统一大小写、同句替换片段及整句声学代价。
# Dataset | sentences | systems | source labels used for scoring
# English | 24        | 5       | 0
"""Min-READ shared text, with each candidate independently restored to its own interval."""

from __future__ import annotations
import argparse
from pathlib import Path

import torch
from audit_fifth_base import R, corpus_dir, line, rows, join
from audit_fifth_score import Audio, CosyVoice2AudioGivenText, READScore, load_corpus
from audit_short24 import ROOT, SIZES
from audit_live24_prior import PAIRED
from utils.normalizer import lm


def normalized(text):
    return lm(text, "en")


def measure(engine, audio, seq):
    seen = {}

    def frames(text):
        if text not in seen:
            values, attn, _ = engine.frame_scores(audio, text=text, align=True)
            del attn
            assert len(values) == seq[-1]["end"]
            seen[text] = values.detach().float().cpu()
        return seen[text]

    def partial(h, s):
        return float(frames(h)[s["start"] : s["end"]].sum())

    raw = [join(s["texts"][k] for s in seq) for k in range(5)]
    common = [min(zip(s["reads"], s["texts"], strict=True))[1] for s in seq]
    out = {x: [] for x in ("repeated", "lower", "shared", "paired", "whole", "title", "full_title")}
    for i, s in enumerate(seq):
        candidates = [join([*common[:i], t, *common[i + 1 :]]) for t in s["texts"]]
        out["repeated"].append([partial(x, s) for x in raw])
        out["lower"].append([partial(normalized(x), s) for x in raw])
        out["shared"].append([partial(x, s) for x in candidates])
        out["paired"].append([partial(normalized(x), s) for x in candidates])
        out["whole"].append([float(frames(normalized(x)).sum()) for x in candidates])
        out["title"].append([partial(normalized(x).title(), s) for x in candidates])
        out["full_title"].append([float(frames(normalized(x).title()).sum()) for x in candidates])
    return out


def score(dest, folder):
    model = READScore(CosyVoice2AudioGivenText(R / "weights/CosyVoice2-0.5B", device="cuda"))
    with torch.inference_mode(), dest.open("x") as f:
        for ds in SIZES:
            scores = rows(folder / (ds + ".jsonl"))
            ignore = rows(ROOT.parent / "base" / (ds + ".jsonl")).keys() - scores.keys()
            for uid, wav, sr, _ in load_corpus(ds, corpus_dir(ds), exclude_ids=ignore):
                seq = scores[uid]["fifth"] or scores[uid]["placebo"]
                branches = measure(model, Audio(wav, sr), seq)
                delta = max(
                    abs(a - b)
                    for s, calc in zip(seq, branches["repeated"], strict=True)
                    for a, b in zip(s["reads"], calc, strict=True)
                )
                f.write(line(dict(id=uid, scores=branches, max_delta=delta)))
                f.flush()
                print(uid, len(seq), delta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=PAIRED)
    args = p.parse_args()
    score(args.out, args.folder)
