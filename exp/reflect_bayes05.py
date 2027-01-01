"""Five paths and a shared retrieved context with Qwen2-0.5B, pure Bayes only."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from eval.postedit import load_candidates, stage_name
from exp.chapter_sources import citations
from exp.postedit import hypotheses
from exp.postedit_context import causal_history, contexts
from exp.reflect_table2 import rows_at
from model.backends.grounded_postedit import GroundedPostEditor
from model.probability.bayes05 import (
    MAX_UNITS,
    UNIT,
    WEIGHT,
    context,
    decode,
    normalize,
    validate_checkpoint,
)


def halve_retrieval(history, passage):
    """Keep all available history and the higher-ranked half of retrieval, rounding up."""
    from model.probability.bayes05 import tail

    before, retrieval, _ = context(history, passage, None).split("\n")
    count = len(UNIT.findall(retrieval))
    return before + "\n" + tail(retrieval, (count + 1) // 2) + "\n"


def score(prior, segments, prompt, weight=WEIGHT):
    losses = prior.losses(prompt, segments, normalize)
    text, trace = decode(segments, losses, weight)
    return dict(
        texts=[text],
        weight=weight,
        segments=trace,
        context_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        context_units=len(UNIT.findall(prompt)),
        context_tokens=min(4096, len(prior.tokenizer.encode(prompt, add_special_tokens=False))),
    )


def run(args, prior):
    validate_checkpoint(prior.model.config)
    ds = args.dataset
    data = hypotheses(args.input)
    rows = load_candidates(args.llm_dir, ds, [data])
    aligned = rows_at(args.run_dir, ds, stage_name("segments", args.llm_dir, ds))
    if aligned.keys() != data.keys():
        raise ValueError("Expected one complete alignment per input")
    if args.prior_transcripts:
        histories = contexts(ds, data, args.prior_transcripts, "prev20")
        quotes = citations(ds, data, rows, args.chapter_cache)
    else:
        if args.chapter_cache:
            raise ValueError("Chapter cache requires public chapter data")
        histories = causal_history(ds, data)
        quotes = {}
    with args.out.open("x") as out:
        for uid, hyp in data.items():
            row = rows[uid]
            prev = histories[uid][1]
            if args.prior_transcripts:
                editor = GroundedPostEditor(
                    history=prev,
                    provider_id=row["search_provider"],
                    save_public_prior=True,
                    save_chapter_sources=True,
                    distinct_excerpts=row.get("distinct_excerpts", False),
                    edition_retry=row.get("edition_retry", False),
                )
                if row.get("web") != "public" or row["request_sha256"] != editor.fingerprint(hyp):
                    raise ValueError("Invalid public request fingerprint")
            else:
                from model.backends.term_postedit import input_hash

                if row["request_sha256"] != input_hash(ds, hyp, prev):
                    raise ValueError("Invalid causal input fingerprint")
            passage = quotes.get(uid) or row["public_prior"]
            prompt = (
                halve_retrieval(prev, passage)
                if getattr(args, "halve_retrieval", False)
                else context(prev, passage, args.max_units)
            )
            result = score(prior, aligned[uid]["segments"], prompt)
            out.write(json.dumps(dict(id=uid, **result), ensure_ascii=False, allow_nan=False) + "\n")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run-dir", "llm-dir", "input", "qwen-dir", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--dataset", required=True, choices=("LS-clean", "LS-other", "SPGI-val", "ASRU-test", "TALCS-test")
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--prior-transcripts", type=Path, help="Disjoint preceding public transcripts for a subset"
    )
    group.add_argument(
        "--hyp-history", action="store_true", help="Full frozen four-way hypothesis history only"
    )
    p.add_argument("--chapter-cache", type=Path, help="Local publications for previously retrieved books")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--max-units", type=int, default=MAX_UNITS)
    budget.add_argument(
        "--halve-retrieval",
        action="store_true",
        help="Retain all history and the last half of retrieved evidence only, instead of a joint cap",
    )
    return p


if __name__ == "__main__":
    from model.probability.segment_prior import SegmentPrior

    os.umask(0o077)
    p = parser()
    args = p.parse_args()
    if args.max_units < 1 or not (args.qwen_dir / "config.json").is_file():
        p.error("Expected a positive context size and local base checkpoint")
    run(args, SegmentPrior(str(args.qwen_dir)))
