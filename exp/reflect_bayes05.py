"""Five paths with Qwen2-0.5B and pure Bayes. Use only preceding transcripts in the 4096-token window."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from eval.postedit import load_candidates, stage_name
from exp.postedit import hypotheses
from exp.postedit_context import contexts
from exp.reflect_table2 import rows_at
from model.backends.grounded_postedit import GroundedPostEditor
from model.backends.llm_postedit import DeepSeekPostEditor
from model.probability.bayes05 import (
    UNIT,
    WEIGHT,
    context,
    decode,
    normalize,
    validate_checkpoint,
)


def score(prior, segments, prompt, weight=WEIGHT):
    losses = prior.losses(prompt, segments, normalize)
    text, trace = decode(segments, losses, weight)
    return dict(
        texts=[text],
        weight=weight,
        segments=trace,
        context_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        context_units=len(UNIT.findall(prompt)),
        context_tokens=len(prior.history_ids(prompt)),
    )


def run(args, prior):
    validate_checkpoint(prior.model.config)
    ds = args.dataset
    data = hypotheses(args.input)
    rows = load_candidates(args.llm_dir, ds, [data])
    aligned = rows_at(args.run_dir, ds, stage_name("segments", args.llm_dir, ds))
    if aligned.keys() != data.keys():
        raise ValueError("Expected one complete alignment per input")
    histories = contexts(ds, data, args.prior_transcripts) if args.prior_transcripts else {}
    with args.out.open("x") as out:
        for uid, hyp in data.items():
            row = rows[uid]
            prev = histories[uid][1] if histories else ""
            if row["web"] == "public":
                editor = GroundedPostEditor(history=prev, provider_id=row["search_provider"])
            else:
                editor = DeepSeekPostEditor(history=prev, web=row["web"], thinking=row.get("thinking", "disabled"))
            if row["request_sha256"] != editor.fingerprint(hyp):
                raise ValueError("Candidate request does not match this hypothesis and prior history")
            prompt = context(prev)
            result = score(prior, aligned[uid]["segments"], prompt)
            out.write(json.dumps(dict(id=uid, **result), ensure_ascii=False, allow_nan=False) + "\n")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run-dir", "llm-dir", "input", "qwen-dir", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--dataset", required=True, choices=("LS-clean", "LS-other", "SPGI-val", "ASRU-test", "TALCS-test")
    )
    p.add_argument("--prior-transcripts", type=Path, help="Use the preceding 20 GT transcripts, if supplied")
    return p


if __name__ == "__main__":
    from model.probability.segment_prior import SegmentPrior

    os.umask(0o077)
    p = parser()
    args = p.parse_args()
    if not (args.qwen_dir / "config.json").is_file():
        p.error("Expected a local base checkpoint")
    run(args, SegmentPrior(str(args.qwen_dir)))
