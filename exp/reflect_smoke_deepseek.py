"""REFLECT smoke experiment using DeespeekFlashApiTextPrior (deepseek-v4-flash)."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from eval.wer import edits
from utils import normalizer
from model.probability.deepseek import DEFAULT_BASE_URL, DEFAULT_MODEL, DeespeekFlashApiTextPrior


def corpus_wer(cases: list[dict], hypotheses: list[str]) -> float:
    errors = total = 0
    for case, hypothesis in zip(cases, hypotheses, strict=True):
        ref = normalizer.wer(case["gt"])
        errors += edits(ref, normalizer.wer(hypothesis))
        total += len(ref)
    return 100.0 * errors / total


def select(rows: list[dict], lambda_: float) -> list[str]:
    return [
        min(
            row["candidates"],
            key=lambda c: c["read"] + lambda_ * c["context_text_nll"],
        )["text"]
        for row in rows
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", type=Path,
        default=Path("exp/results/homophone-local-read-librispeech/cases.json"),
    )
    parser.add_argument(
        "--read-scores", type=Path,
        default=Path("exp/results/reflect-smoke/scores.json"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("exp/results/reflect-smoke-deepseek"),
    )
    parser.add_argument("--api-key", default=os.environ.get("DEEPSEEK_API_KEY"))
    parser.add_argument("--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--aligned-prob", type=float, default=0.5)
    parser.add_argument("--rank-decay", type=float, default=2.5)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    base_rows = json.loads(args.read_scores.read_text(encoding="utf-8"))
    prior = DeespeekFlashApiTextPrior(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        aligned_prob=args.aligned_prob,
        rank_decay=args.rank_decay,
    )

    rows = []
    for base in base_rows:
        texts = [c["text"] for c in base["candidates"]]
        context = base["context"]
        grouped = prior.score_group(texts, [context] * len(texts))
        candidates = []
        for c, tok_scores in zip(base["candidates"], grouped, strict=True):
            nll = float(-sum(s.log_prob for s in tok_scores))
            candidates.append({
                "text": c["text"],
                "read": c["read"],
                "context_text_nll": nll,
            })
        rows.append({
            "id": base["id"],
            "gt": base["gt"],
            "context": context,
            "candidates": candidates,
        })
        print(f"Scored {base['id']} via {args.model}", flush=True)

    (args.output / "scores.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")

    grid = [0.0, *np.geomspace(1e-3, 100.0, 1001).tolist()]
    trials = [(corpus_wer(cases, select(rows, lam)), lam) for lam in grid]
    reflect_wer, best_lam = min(trials)
    first = corpus_wer(cases, [r["candidates"][0]["text"] for r in rows])
    second = corpus_wer(cases, [r["candidates"][1]["text"] for r in rows])
    read_wer = corpus_wer(cases, select(rows, 0.0))
    oracle = corpus_wer(
        cases,
        [min([c["text"] for c in r["candidates"]], key=lambda t: edits(normalizer.wer(c_case["gt"]), normalizer.wer(t)))
         for c_case, r in zip(cases, rows, strict=True)],
    )
    summary = {
        "model": args.model,
        "aligned_prob": args.aligned_prob,
        "rank_decay": args.rank_decay,
        "lambda": best_lam,
        "first": first,
        "second": second,
        "read": read_wer,
        "reflect": reflect_wer,
        "oracle": oracle,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
