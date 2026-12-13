"""Standalone set-partition REFLECT evaluation: A = {top1} U {k : R_k <= R_top1}.

Fixed paper acoustic bypass margin gamma = 0.05 (0.95x READ top-1 bias).
Only length-scaling exponent alpha is tuned on merged dev.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from exp.reflect_table1 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RUN_DIR,
    DEV_DATASETS,
    _load_dataset_bundle,
)

DEFAULT_TEST_DATASETS = ("LS-clean", "LS-other", "TEDLIUM3-test")
DEFAULT_QWEN7B_DIR = "/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/weights/Qwen2.5-7B"


def pick_set_partition(item: dict, *, gamma: float = 0.05, alpha: float = 0.40) -> int:
    raw_read = item["read"]
    best_k = min(range(len(raw_read)), key=lambda k: raw_read[k])
    if best_k != 0 and raw_read[best_k] < (1.0 - gamma) * raw_read[0]:
        return best_k
    admissible = [0] + [k for k in range(1, len(raw_read)) if raw_read[k] <= raw_read[0]]
    if len(admissible) == 1:
        return 0
    return min(admissible, key=lambda k: item["lm"][k] / (item["lens"][k] ** alpha))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--read-stage", default="read_norm")
    parser.add_argument("--lm-stage", default="lm_qwen25_7b")
    parser.add_argument("--qwen-dir", default=DEFAULT_QWEN7B_DIR)
    parser.add_argument("--gamma", type=float, default=0.05)
    parser.add_argument("--dataset", action="append", dest="datasets")
    args = parser.parse_args()

    test_datasets = tuple(args.datasets) if args.datasets else DEFAULT_TEST_DATASETS
    tok = AutoTokenizer.from_pretrained(args.qwen_dir, local_files_only=True)

    def attach_lens(bundle: list[dict]) -> list[dict]:
        for x in bundle:
            x["lens"] = [max(1, len(tok.encode(t, add_special_tokens=False))) if t else 1 for t in x["texts"]]
        return bundle

    dev_items = []
    for ds in DEV_DATASETS:
        dev_items.extend(
            attach_lens(
                _load_dataset_bundle(
                    args.run_dir, ds, args.data,
                    lm_stage=args.lm_stage, read_stage=args.read_stage, top1_weight=1.0,
                )
            )
        )

    alphas = np.linspace(0.0, 1.2, 25).tolist()
    total_dev_words = sum(x["ref_len"] for x in dev_items)
    best_err = None
    best_alpha = 0.0
    for alpha in alphas:
        err = sum(x["edits"][pick_set_partition(x, gamma=args.gamma, alpha=alpha)] for x in dev_items)
        if best_err is None or err < best_err:
            best_err = err
            best_alpha = alpha

    dev_wer = 100.0 * best_err / total_dev_words
    lines = [
        f"# REFLECT Set-Partition Evaluation (`{args.lm_stage}`, fixed $\\gamma={args.gamma:.2f}$)",
        "",
        f"- Rule: $\\mathcal{{A}} = \\{{\\text{{top1}}\\}} \\cup \\{{k : R_k \\le R_{{\\text{{top1}}}}\\}}$",
        f"- Merged dev sets: {', '.join(DEV_DATASETS)} ({len(dev_items)} utterances)",
        f"- Tuned $\\alpha^* = {best_alpha:.2f}$ (merged dev WER: {dev_wer:.2f}%)",
        "",
        "| Dataset | 1st | 2nd | Rescoring w/ READ | Rescoring w/ REFLECT | Oracle |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ds in test_datasets:
        bundle = attach_lens(
            _load_dataset_bundle(
                args.run_dir, ds, args.data,
                lm_stage=args.lm_stage, read_stage=args.read_stage, top1_weight=1.0,
            )
        )
        total_w = sum(x["ref_len"] for x in bundle)
        first_err = sum(x["edits"][0] for x in bundle)
        sec_items = [x for x in bundle if len(x["texts"]) >= 2]
        sec_w = sum(x["ref_len"] for x in sec_items)
        sec_err = sum(x["edits"][1] for x in sec_items)
        ora_err = sum(min(x["edits"]) for x in bundle)
        read_err = sum(
            x["edits"][min(range(len(x["read"])), key=lambda k: x["read"][k] * (1.0 - args.gamma if k == 0 else 1.0))]
            for x in bundle
        )
        ref_err = sum(x["edits"][pick_set_partition(x, gamma=args.gamma, alpha=best_alpha)] for x in bundle)
        lines.append(
            f"| {ds} | {100*first_err/total_w:.2f} | {100*sec_err/sec_w:.2f} | {100*read_err/total_w:.2f} | {100*ref_err/total_w:.2f} | {100*ora_err/total_w:.2f} |"
        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()

