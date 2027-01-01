"""Five-way guard6 with a shared, retrieved LM context. Offline, no reference inputs."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

from eval.postedit import load_candidates, stage_name
from eval.wer import words
from exp.postedit import hypotheses
from exp.postedit_context import contexts
from exp.reflect_table2 import SYSTEMS, _normalize_for_lm, _read_seg_winner, _select_base_system, rows_at
from model.backends.grounded_postedit import GroundedPostEditor


def context(public_prior, previous, *, evidence_last=False):
    first, second = (previous, public_prior) if evidence_last else (public_prior, previous)
    return _normalize_for_lm(first) + "\n" + _normalize_for_lm(second) + "\n"


def length(text):
    """Count word units and the largest exact tandem repeat beyond two copies."""
    units = tuple(t for t in words(text) if t != ".")
    n = len(units)
    surplus = 0
    for width in range(1, min(8, n // 3) + 1):
        run = 0
        for j in range(width, n):
            run = run + 1 if units[j] == units[j - width] else 0
            if run >= 2 * width:
                surplus = max(surplus, (run // width - 1) * width)
    return n, surplus


def score(texts, reads, losses, weight):
    """Frozen guard6 cost, with one common LM scale. No per-source features."""
    if not (len(texts) == len(reads) == len(losses) == 5):
        raise ValueError("Expected five aligned alternatives")
    if not all(math.isfinite(x) and x >= 0 for x in (*reads, *losses, weight)):
        raise ValueError("Expected finite nonnegative costs and weight")
    sizes = [length(t) for t in texts]
    cap = median(n - r if r >= 6 else n for n, r in sizes)
    costs = []
    for (n, r), a, lm in zip(sizes, reads, losses, strict=True):
        value = a + weight * (lm - 4.5 * min(n, cap))
        if r >= 6:
            value += weight * 4.5 * max(0, n - cap)
        costs.append(value)
    return costs


def decode(segments, losses, weight=0.63, *, base=None, gamma=0.05, tau=None):
    """Keep guard6 intact, optionally apply Table 2's original READ eligibility gate."""
    if not math.isfinite(gamma) or not 0 <= gamma < 1:
        raise ValueError("Invalid gamma")
    if tau is not None and (not math.isfinite(tau) or tau < 0 or base not in range(len(SYSTEMS))):
        raise ValueError("READ gating requires a finite nonnegative tau and an original base")

    parts = []
    trace = []
    for seg, nll in zip(segments, losses, strict=True):
        texts, reads = seg["texts"], seg["reads"]
        costs = score(texts, reads, nll, weight)
        if tau is None:
            admissible = list(range(5))
            win = min(admissible, key=lambda j: (costs[j], reads[j], texts[j]))
        else:
            # As in reflect_table2._decode_utterance, the discount affects
            # eligibility, never the acoustic term inside the joint cost.
            limit = (1.0 - gamma) * reads[base] * (1.0 + tau)
            admissible = [base] + [j for j in range(5) if j != base and reads[j] <= limit]
            win = min(admissible, key=lambda j: (costs[j], j != base))
        parts.append(texts[win])
        trace.append(dict(index=win, costs=costs, reads=reads, losses=nll, admissible=admissible))
    return " ".join(filter(None, parts)), trace


def run(args, prior):
    dataset = args.dataset
    data = hypotheses(args.input)
    histories = contexts(dataset, data, args.prior_transcripts, "prev20")
    rows = load_candidates(args.llm_dir, dataset, [data])
    stage = stage_name("segments", args.llm_dir, dataset)
    aligned = rows_at(args.run_dir, dataset, stage)
    if aligned.keys() != data.keys():
        raise ValueError("Post-edit and segment IDs must match the entire input")
    tau = getattr(args, "read_tau", None)
    gamma = getattr(args, "gamma", 0.05)
    base = None
    if tau is not None:
        base_dir = getattr(args, "base_run_dir", None)
        full = rows_at(base_dir, dataset, "segments") if base_dir else aligned
        if not full or not data.keys() <= full.keys():
            raise ValueError("Expected a complete corpus of original READ totals for the base")
        base = _select_base_system(full)
    with args.out.open("x") as out:
        for uid, hyp in data.items():
            row = rows[uid]
            prev = histories[uid][1]
            editor = GroundedPostEditor(
                history=prev,
                provider_id=row.get("search_provider", ""),
                save_public_prior=True,
                distinct_excerpts=row.get("distinct_excerpts", False),
                edition_retry=row.get("edition_retry", False),
            )
            if row.get("web") != "public" or row.get("request_sha256") != editor.fingerprint(hyp):
                raise ValueError("Post-edit history or input changed, or --save-public-prior was missing")
            segments = aligned[uid]["segments"]
            prompt = context(row["public_prior"], prev, evidence_last=getattr(args, "evidence_last", False))
            if tau is None:
                losses = prior.losses(prompt, segments, _normalize_for_lm)
            else:
                draft = [s["texts"][_read_seg_winner(s, base, gamma)] for s in segments]
                losses = prior.losses(prompt, segments, _normalize_for_lm, draft_texts=draft)
            text, scores = decode(segments, losses, args.lm_weight, base=base, gamma=gamma, tau=tau)
            result = dict(id=uid, texts=[text], weight=args.lm_weight, segments=scores)
            if tau is not None:
                result.update(base=base, gamma=gamma, read_tau=tau)
            out.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    from model.probability.segment_prior import SegmentPrior

    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("run-dir", "llm-dir", "input", "prior-transcripts", "qwen-dir", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--dataset", choices=("LS-clean", "LS-other", "SPGI-val"), required=True)
    p.add_argument("--lm-weight", type=float, default=0.63)
    p.add_argument(
        "--read-tau", type=float, help="Enable the original Table 2 READ eligibility gate and draft prefix"
    )
    p.add_argument(
        "--gamma",
        type=float,
        help="Discount the corpus base for gating and draft selection (default 0.05, 0 disables)",
    )
    p.add_argument(
        "--base-run-dir",
        type=Path,
        help="Four-system Table 2 segments directory for corpus base selection on a subset",
    )
    p.add_argument(
        "--evidence-last",
        action="store_true",
        help="Put retrieved excerpts immediately before the current transcript",
    )
    args = p.parse_args()
    if args.read_tau is None and (args.gamma is not None or args.base_run_dir):
        p.error("--gamma and --base-run-dir require --read-tau")
    if args.gamma is None:
        args.gamma = 0.05
    if not 0 <= args.gamma < 1 or (
        args.read_tau is not None and (not math.isfinite(args.read_tau) or args.read_tau < 0)
    ):
        p.error("Expected 0 <= gamma < 1 and finite nonnegative tau")
    if not math.isfinite(args.lm_weight) or args.lm_weight < 0:
        p.error("Expected a finite nonnegative LM weight")
    if not args.qwen_dir.is_dir():
        p.error("Expected a local Qwen base checkpoint")
    run(args, SegmentPrior(str(args.qwen_dir)))
