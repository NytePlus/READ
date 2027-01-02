# 实验目的：在冻结的五路和分段上比较两种 Qwen 文本先验与只读检索前文，不调整任何分路权重。
# Inputs | paths | contexts                         | acoustic changes
#     24 |     5 | past, previous, web, related, ASR | 0
"""No current references, target terms, paths or labels in the LM history."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_fifth_base import LM, R, line, read, rows
from audit_fifth_score import Engine
from audit_short24 import ROOT, SIZES, cohort, queries_for
from model.backends.grounded_postedit import passages as public_passages
from model.backends.spelling import RANKED_DOCUMENT_LIMIT
from utils.normalizer import lm

LIVE = ROOT.parent / "live24"
PAIRED = LIVE / "rdlive24d/single/score"
MODELS = {"small": LM, "large": R / "weights/Qwen2.5-7B", "medium": R / "weights/Qwen2.5-3B"}


class Prior(Engine):
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.net = (
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, local_files_only=True)
            .cuda()
            .eval()
        )
        self.bos = self.net.config.bos_token_id
        if self.bos is None:
            self.bos = self.tokenizer.eos_token_id


def corpus(folder=PAIRED):
    prior = {q["id"]: q for q in queries_for(cohort(), "prev20")}
    for ds in SIZES:
        src = ROOT.parent / "base" / (ds + ".jsonl")
        results = rows(folder / (ds + ".jsonl"))
        with src.open() as ids, src.with_suffix(".bin").open("rb") as binary:
            for line_ in ids:
                record = json.loads(line_)
                uid = record["id"]
                if uid not in results:
                    continue
                q = prior[uid]
                assert record["hyp"] == q["current"]
                binary.seek(record["offset"])
                hist = np.frombuffer(binary.read(record["size"] * 4), dtype="<i4").tolist()
                row = results[uid]
                yield ds, q, hist, row["fifth"] or row["placebo"]


def passages(proof):
    return public_passages(proof["evidence"], proof["links"])


def contexts(model, q, hist, proof, extra=False):
    text = passages(proof)
    prev = lm(q["history"], "en")
    book = lm(text, "en")

    def add(prior, tail):
        return (list(prior) + model.encode(tail))[-4096:]

    variants = {
        "past": hist,
        "previous": add([], prev + "\n"),
        "web": add(hist, "\n" + book + "\n"),
        "related": add([], book + "\n" + prev + "\n"),
        "source": add(hist, "\nSource material:\n" + text + "\nTranscript:\n"),
    }
    if extra:
        docs = (list(proof["links"].values()) or proof["evidence"])[:RANKED_DOCUMENT_LIMIT]
        titles = lm("\n".join(dict.fromkeys(d["title"] for d in reversed(docs))), "en")
        variants.update(
            tail=add([], prev + "\n" + book + "\n"),
            heading=add([], titles + "\n" + prev + "\n"),
            raw=add([], text + "\n" + prev + "\n"),
            rawtail=add([], prev + "\n" + text + "\n"),
        )
        note_file = LIVE / "notes" / (q["id"] + ".json")
        if note_file.exists():
            info = read(note_file)
            assert info["id"] == q["id"]
            note = lm(info["text"], "en")
            variants["note"] = add([], book + "\n" + note + "\n" + prev + "\n")
    return variants


def main(out, size, folder, extra, snapshot, *, model=None, only=None):
    if model is None:
        model = Prior(MODELS[size])
    with torch.inference_mode(), out.open("x") as f:
        for ds, q, hist, seq in corpus(folder):
            uid = q["id"]
            proof = read(snapshot / "single/requests" / uid / "proof.json")
            info = {}
            for key, history in contexts(model, q, hist, proof, extra).items():
                if only and key != only:
                    continue
                parts = [dict(s) for s in seq]
                model.language_scores([parts], [], history, "en")
                info[key] = [s["losses"] for s in parts]
            f.write(line(dict(id=uid, scores=info)))
            f.flush()
            print(ds, uid, len(seq), len(info))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("size", choices=MODELS)
    p.add_argument("--folder", type=Path, default=PAIRED)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--snapshot", type=Path, default=LIVE)
    a = p.parse_args()
    main(a.out, a.size, a.folder, a.extra, a.snapshot)
