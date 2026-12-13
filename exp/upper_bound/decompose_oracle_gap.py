"""Oracle-gap A/B/C decomposition and LM-branch upper bound (LM Oracle).

For utterances where REFLECT does not select an oracle-WER candidate, decomposes
the missed utterances and WER gap into three mutually exclusive categories:
  - A (语言分支): gate activated (|admissible| >= 2) and an oracle candidate is
    inside the admissible set, but the LM picked a worse candidate.
  - B (声学分支): acoustic bypass triggered (R_best < (1 - gamma) * R_0) and missed
    oracle, OR gate activated but no oracle candidate is in the admissible set.
  - C (门控未激活): gate not activated (admissible == {top1}, so top-1 was kept),
    while the oracle candidate is a non-top1 hypothesis.

Also computes **LM Oracle**: the minimum achievable WER if the LM branch always
picks the lowest-WER candidate inside the admissible set while keeping the
acoustic gate fixed.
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


def _get_gate_state(item: dict, *, gamma: float, tau: float | None, mode: str) -> tuple[bool, int | None, list[int]]:
    """Return (bypassed, bypass_idx, admissible_indices)."""
    raw_read = item["read"]
    r0_adj = (1.0 - gamma) * raw_read[0]
    best_k = min(range(len(raw_read)), key=lambda k: raw_read[k])
    if best_k != 0 and raw_read[best_k] < r0_adj:
        return True, best_k, [best_k]
    if mode == "set-partition":
        admissible = [0] + [k for k in range(1, len(raw_read)) if raw_read[k] <= raw_read[0]]
    else:
        assert tau is not None
        thr = r0_adj * (1.0 + tau)
        admissible = [0] + [k for k in range(1, len(raw_read)) if raw_read[k] <= thr]
    return False, None, admissible


def _pick_idx(item: dict, *, gamma: float, tau: float | None, alpha: float, mode: str) -> tuple[int, bool, list[int]]:
    bypassed, bypass_k, admissible = _get_gate_state(item, gamma=gamma, tau=tau, mode=mode)
    if bypassed:
        assert bypass_k is not None
        return bypass_k, True, admissible
    if len(admissible) == 1:
        return 0, False, admissible
    chosen = min(admissible, key=lambda k: item["lm"][k] / (item["lens"][k] ** alpha))
    return chosen, False, admissible


def _tune_dev(dev_items: list[dict], *, gamma: float, mode: str) -> tuple[float | None, float, float]:
    total_dev_words = sum(x["ref_len"] for x in dev_items)
    alphas = np.linspace(0.0, 1.2, 25).tolist()

    bypass_err = 0
    gated_dev = []
    for x in dev_items:
        raw_read = x["read"]
        r0_adj = (1.0 - gamma) * raw_read[0]
        best_k = min(range(len(raw_read)), key=lambda k: raw_read[k])
        if best_k != 0 and raw_read[best_k] < r0_adj:
            bypass_err += x["edits"][best_k]
        else:
            ratios = [0.0] + [raw_read[k] / r0_adj for k in range(1, len(raw_read))]
            gated_dev.append((ratios, raw_read, x["lm"], x["lens"], x["edits"]))

    if mode == "set-partition":
        best_err = None
        best_alpha = 0.0
        for alpha in alphas:
            err = bypass_err
            for _, raw_read, lm, lens, edits in gated_dev:
                best_i = 0
                best_v = lm[0] / (lens[0] ** alpha)
                r0 = raw_read[0]
                for k in range(1, len(raw_read)):
                    if raw_read[k] <= r0:
                        v = lm[k] / (lens[k] ** alpha)
                        if v < best_v:
                            best_v = v
                            best_i = k
                err += edits[best_i]
            if best_err is None or err < best_err:
                best_err = err
                best_alpha = alpha
        assert best_err is not None
        return None, best_alpha, 100.0 * best_err / total_dev_words

    taus = np.linspace(0.0, 0.08, 161).tolist()
    best_err = None
    best_tau = 0.0
    best_alpha = 0.0
    for alpha in alphas:
        scaled = [
            (ratios, [lm[k] / (lens[k] ** alpha) for k in range(len(lm))], edits)
            for ratios, _, lm, lens, edits in gated_dev
        ]
        for tau in taus:
            thr = 1.0 + tau
            err = bypass_err
            for ratios, lm_s, edits in scaled:
                best_i = 0
                best_v = lm_s[0]
                for k in range(1, len(ratios)):
                    if ratios[k] <= thr and lm_s[k] < best_v:
                        best_v = lm_s[k]
                        best_i = k
                err += edits[best_i]
            if best_err is None or err < best_err:
                best_err = err
                best_tau = tau
                best_alpha = alpha
    assert best_err is not None
    return best_tau, best_alpha, 100.0 * best_err / total_dev_words


def _analyze_bundle(items: list[dict], *, gamma: float, tau: float | None, alpha: float, mode: str) -> dict:
    total_utts = len(items)
    total_words = sum(x["ref_len"] for x in items)

    reflect_err = 0
    oracle_err = 0
    lm_oracle_err = 0

    miss_n = 0
    a_n = b_n = c_n = 0
    a_gap = b_gap = c_gap = 0

    for x in items:
        edits = x["edits"]
        ora_e = min(edits)
        oracle_err += ora_e

        chosen, bypassed, admissible = _pick_idx(x, gamma=gamma, tau=tau, alpha=alpha, mode=mode)
        ref_e = edits[chosen]
        reflect_err += ref_e

        # LM Oracle: best possible choice inside the fixed acoustic gate
        if bypassed or len(admissible) == 1:
            lm_oracle_err += ref_e
        else:
            lm_oracle_err += min(edits[k] for k in admissible)

        if ref_e > ora_e:
            miss_n += 1
            gap = ref_e - ora_e
            if not bypassed and len(admissible) == 1:
                c_n += 1
                c_gap += gap
            elif not bypassed and min(edits[k] for k in admissible) == ora_e:
                a_n += 1
                a_gap += gap
            else:
                b_n += 1
                b_gap += gap

    return {
        "total_utts": total_utts,
        "total_words": total_words,
        "reflect_err": reflect_err,
        "oracle_err": oracle_err,
        "lm_oracle_err": lm_oracle_err,
        "miss_n": miss_n,
        "a_n": a_n,
        "b_n": b_n,
        "c_n": c_n,
        "a_gap": a_gap,
        "b_gap": b_gap,
        "c_gap": c_gap,
    }


def _format_row(name: str, s: dict, *, show_gap_share: bool = False) -> str:
    w = s["total_words"]
    miss = s["miss_n"]
    total_gap = s["reflect_err"] - s["oracle_err"]
    gap_pct = 100.0 * total_gap / w
    lm_oracle_wer = 100.0 * s["lm_oracle_err"] / w

    def fmt_cat(n: int, gap: int) -> str:
        n_pct = 100.0 * n / miss if miss > 0 else 0.0
        g_wer = 100.0 * gap / w
        if show_gap_share and total_gap > 0:
            g_share = 100.0 * gap / total_gap
            return f"{n} 句 ({n_pct:.1f}%) / +{g_wer:.2f}% ({g_share:.1f}%)"
        return f"{n} 句 ({n_pct:.1f}%) / +{g_wer:.2f}%"

    return (
        f"| {name} | {miss} / {s['total_utts']} | +{gap_pct:.2f}% "
        f"| {fmt_cat(s['a_n'], s['a_gap'])} "
        f"| {fmt_cat(s['b_n'], s['b_gap'])} "
        f"| {fmt_cat(s['c_n'], s['c_gap'])} "
        f"| {lm_oracle_wer:.2f}% |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--read-stage", default="read_norm")
    parser.add_argument("--lm-stage", default="lm_qwen25_7b")
    parser.add_argument("--qwen-dir", default=DEFAULT_QWEN7B_DIR)
    parser.add_argument("--gamma", type=float, default=0.05)
    parser.add_argument("--mode", choices=("gated", "set-partition"), default="gated")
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

    best_tau, best_alpha, dev_wer = _tune_dev(dev_items, gamma=args.gamma, mode=args.mode)

    all_test_items = []
    per_ds_stats: list[tuple[str, dict]] = []
    for ds in test_datasets:
        bundle = attach_lens(
            _load_dataset_bundle(
                args.run_dir, ds, args.data,
                lm_stage=args.lm_stage, read_stage=args.read_stage, top1_weight=1.0,
            )
        )
        all_test_items.extend(bundle)
        per_ds_stats.append((ds, _analyze_bundle(bundle, gamma=args.gamma, tau=best_tau, alpha=best_alpha, mode=args.mode)))

    merged_stats = _analyze_bundle(all_test_items, gamma=args.gamma, tau=best_tau, alpha=best_alpha, mode=args.mode)

    param_desc = (
        f"$\\gamma={args.gamma:.2f}, \\tau^*={best_tau:.4f}, \\alpha^*={best_alpha:.2f}$"
        if args.mode == "gated"
        else f"$\\gamma={args.gamma:.2f}, \\alpha^*={best_alpha:.2f}$ (set-partition)"
    )
    lines = [
        f"# Oracle Gap Decomposition & LM Oracle (`{args.lm_stage}`, `{args.mode}`)",
        "",
        f"- Params: {param_desc} (merged dev WER: {dev_wer:.2f}%)",
        f"- Merged Test WER: REFLECT {100.0 * merged_stats['reflect_err'] / merged_stats['total_words']:.2f}% | "
        f"LM Oracle {100.0 * merged_stats['lm_oracle_err'] / merged_stats['total_words']:.2f}% | "
        f"Global Oracle {100.0 * merged_stats['oracle_err'] / merged_stats['total_words']:.2f}%",
        "",
        "| Dataset | 未命中句数 | 距 Oracle 差距 | A 类（语言分支） | B 类（声学分支） | C 类（门控未激活） | LM Oracle |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ds, st in per_ds_stats:
        lines.append(_format_row(ds, st, show_gap_share=False))
    lines.append(_format_row("合并 Test", merged_stats, show_gap_share=True))

    print("\n".join(lines))


if __name__ == "__main__":
    main()

