"""Tune REFLECT on merged development data and rescore N-best test candidates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from data.corpora import ALL_DATASETS, DATASET_LANGUAGES, DEV_DATASETS, TEST_DATASETS
from eval.scoring import READScore, REFLECTScore
from exp import config
from exp.data import (
    iter_corpus,
    load_manifest,
    load_nbest_bundle,
    prepare_dev_manifests,
    rows_at,
    shard_writer,
)
from model.probability.models import TextPrior


def build_contexts(dataset: str, data_root: Path) -> dict[str, str]:
    """Consecutive earlier GT transcripts in the same chapter/talk/conversation/call."""
    rows = load_manifest(dataset, data_root)
    if dataset == "ASRU-test":
        # Test IDs are serial numbers, not a recording or conversation ID.
        return {row["id"]: "" for row in rows}
    is_ted = dataset.startswith("TEDLIUM3")
    is_swbd = dataset.startswith("SWBD")
    is_spgi = dataset.startswith("SPGI")

    if is_swbd:
        # Sort within each Switchboard conversation (e.g. sw_4390) by segment start time.
        indexed = []
        for row in rows:
            # id like hub5e00sw_4390_A_374_1129 -> group sw_4390
            parts = row["id"].split("_")
            group = f"{parts[0]}_{parts[1]}"
            indexed.append((group, float(row.get("start", 0.0)), row))
        indexed.sort(key=lambda x: (x[0], x[1]))
        history: dict[str, list[str]] = {}
        contexts: dict[str, str] = {}
        for group, _, row in indexed:
            prev = history.setdefault(group, [])
            contexts[row["id"]] = "\n".join(prev)
            prev.append(row["text"])
        return contexts

    if is_spgi:
        # Group by earnings-call folder hash and sort by numeric segment index.
        indexed = []
        for row in rows:
            folder, seg = row["id"].rsplit("-", 1)
            seg_num = int(seg) if seg.isdigit() else 0
            indexed.append((folder, seg_num, row))
        indexed.sort(key=lambda x: (x[0], x[1]))
        history = {}
        contexts = {}
        for folder, _, row in indexed:
            prev = history.setdefault(folder, [])
            contexts[row["id"]] = "\n".join(prev)
            prev.append(row["text"])
        return contexts

    history = {}
    contexts = {}
    for row in rows:
        uid = row["id"]
        if is_ted:
            group = uid.rsplit("-", 1)[0]
        else:
            group = "-".join(uid.replace("_", "-").split("-")[:2])
        prev = history.setdefault(group, [])
        contexts[uid] = "\n".join(prev)
        prev.append(row["text"])
    return contexts


@torch.inference_mode()
def run_nbest(args):
    from model.backends.whisper import WhisperASR

    model = WhisperASR("large-v3", device=args.device, download_root=args.whisper_dir)
    for dataset in args.datasets:
        with shard_writer(args.run_dir, dataset, "nbest", args.shard_index, args.num_shards) as (seen, write):
            count = len(seen)
            for uid, audio, ref in iter_corpus(
                dataset, args.data,
                shard_index=args.shard_index, num_shards=args.num_shards, exclude_ids=seen,
            ):
                texts = model.asr(audio, n_best=5)
                if not texts:
                    raise RuntimeError(f"Empty Whisper N-best for {dataset}/{uid}")
                write({"id": uid, "reference": ref, "texts": texts})
                count += 1
                if count % 100 == 0:
                    print(f"[nbest] {dataset} shard {args.shard_index}/{args.num_shards}: {count}", flush=True)
        print(f"[nbest] {dataset} shard {args.shard_index}/{args.num_shards}: DONE", flush=True)


@torch.inference_mode()
def run_read(args):
    from utils.normalizer import CosyVoiceTextFrontend
    from model.probability.cosyvoice import CosyVoice2AudioGivenText

    use_norm = getattr(args, "normalize", False)
    stage = config.aligned_read_stage("read_norm" if use_norm else "read")
    model = CosyVoice2AudioGivenText(args.cosyvoice_dir, device=args.device)
    scorer = REFLECTScore(audio_given_text=READScore(model))
    for dataset in args.datasets:
        nbest = rows_at(args.run_dir, dataset, "nbest")
        if not nbest:
            raise RuntimeError(f"Missing nbest predictions for {dataset}")
        with shard_writer(args.run_dir, dataset, stage, args.shard_index, args.num_shards) as (seen, write):
            count = len(seen)
            for uid, audio, _ in iter_corpus(
                dataset, args.data,
                shard_index=args.shard_index, num_shards=args.num_shards, exclude_ids=seen,
            ):
                if uid not in nbest:
                    continue
                texts = nbest[uid]["texts"]
                scoring_texts = [CosyVoiceTextFrontend.pre_normalize(t, DATASET_LANGUAGES[dataset]) for t in texts] if use_norm else texts
                cache = {}
                scores = []
                for t in scoring_texts:
                    if t not in cache:
                        frames, _, _ = scorer.acoustic_frames(audio, text=t)
                        cache[t] = float(frames.sum())
                    scores.append(cache[t])
                write({"id": uid, "scores": scores})
                count += 1
                if count % 100 == 0:
                    print(f"[{stage}] {dataset} shard {args.shard_index}/{args.num_shards}: {count}", flush=True)
        print(f"[{stage}] {dataset} shard {args.shard_index}/{args.num_shards}: DONE", flush=True)


@torch.inference_mode()
def run_lm(args):
    from model.probability.qwen import Qwen2BaseTextPrior, Qwen3BaseTextPrior

    os.environ["HF_HUB_OFFLINE"] = "1"
    prior_cls = Qwen3BaseTextPrior if args.model_family == "qwen3" else Qwen2BaseTextPrior
    prior = prior_cls(model_name=args.qwen_dir, device=args.device)
    scorer = REFLECTScore(text_prior=prior)
    no_context = getattr(args, "no_context", False)
    stage = getattr(args, "lm_stage", None) or ("lm_nocontext" if no_context else "lm")
    for dataset in args.datasets:
        nbest = rows_at(args.run_dir, dataset, "nbest")
        if not nbest:
            raise RuntimeError(f"Missing nbest predictions for {dataset}")
        manifest = load_manifest(dataset, args.data)
        contexts = None if no_context else build_contexts(dataset, args.data)
        lm_stage = config.context_lm_stage(dataset, stage)
        with shard_writer(args.run_dir, dataset, lm_stage, args.shard_index, args.num_shards) as (seen, write):
            count = len(seen)
            for idx, row in enumerate(manifest):
                if idx % args.num_shards != args.shard_index:
                    continue
                uid = row["id"]
                if uid in seen or uid not in nbest:
                    continue
                ctx = "" if no_context else contexts[uid]
                texts = nbest[uid]["texts"]
                cache = {}
                nlls = []
                for t in texts:
                    if t not in cache:
                        cache[t] = float(scorer.token_nll(t, context=ctx).sum())
                    nlls.append(cache[t])
                write({"id": uid, "context_text_nll": nlls})
                count += 1
                if count % 200 == 0:
                    print(f"[{stage}] {dataset} shard {args.shard_index}/{args.num_shards}: {count}", flush=True)
        print(f"[{stage}] {dataset} shard {args.shard_index}/{args.num_shards}: DONE", flush=True)


def _eval_bundle(items: list[dict], lam: float) -> dict:
    total_words = sum(x["ref_len"] for x in items)
    first_err = sum(x["edits"][0] for x in items)
    second_items = [x for x in items if len(x["texts"]) >= 2]
    second_words = sum(x["ref_len"] for x in second_items)
    second_err = sum(x["edits"][1] for x in second_items)
    oracle_err = sum(min(x["edits"]) for x in items)
    read_err = 0
    reflect_err = 0
    scorer = REFLECTScore(lambda_=lam)
    for x in items:
        r_idx = min(range(len(x["texts"])), key=lambda k: x["read"][k])
        read_err += x["edits"][r_idx]
        f_idx = scorer.select(x["read"], x["lm"])
        reflect_err += x["edits"][f_idx]
    return {
        "utterances": len(items),
        "second_utterances": len(second_items),
        "1st": f"{100 * first_err / total_words:.2f}",
        "2nd": f"{100 * second_err / second_words:.2f}" if second_words else "—",
        "read": f"{100 * read_err / total_words:.2f}",
        "reflect": f"{100 * reflect_err / total_words:.2f}",
        "oracle": f"{100 * oracle_err / total_words:.2f}",
        "reflect_err": reflect_err,
        "total_words": total_words,
    }


def _attach_token_lens(bundle: list[dict], tok) -> list[dict]:
    for x in bundle:
        x["lens"] = [max(1, len(tok.encode(t, add_special_tokens=False))) if t else 1 for t in x["texts"]]
    return bundle


def run_evaluate(args):
    read_stage = getattr(args, "read_stage", "read_aligned")
    lm_stage = getattr(args, "lm_stage", "lm")
    top1_weight = getattr(args, "top1_weight", 1.0)
    length_alpha = getattr(args, "length_alpha", None)
    tok = None
    if length_alpha is not None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.qwen_dir, local_files_only=True)

    def _maybe_scale_lm(bundle: list[dict]) -> list[dict]:
        if length_alpha is None:
            return bundle
        _attach_token_lens(bundle, tok)
        for x in bundle:
            x["lm"] = [
                TextPrior.normalize_nll(nll, length, length_alpha)
                for nll, length in zip(x["lm"], x["lens"], strict=True)
            ]
        return bundle

    dev_items = []
    dev_by_ds = {}
    for ds in DEV_DATASETS:
        bundle = _maybe_scale_lm(
            load_nbest_bundle(args.run_dir, ds, args.data, lm_stage=lm_stage, read_stage=read_stage, top1_weight=top1_weight)
        )
        dev_by_ds[ds] = bundle
        dev_items.extend(bundle)

    best_lam, dev_merged_wer = _tune_lambda(dev_items)
    dev_results = {ds: _eval_bundle(dev_by_ds[ds], best_lam) for ds in DEV_DATASETS}
    test_bundles = {
        ds: _maybe_scale_lm(
            load_nbest_bundle(args.run_dir, ds, args.data, lm_stage=lm_stage, read_stage=read_stage, top1_weight=top1_weight)
        )
        for ds in args.datasets
    }
    test_results = {ds: _eval_bundle(test_bundles[ds], best_lam) for ds in args.datasets}

    # 5-group lambda ablation (plus READ-only lambda=0 and LM-only)
    ablation_lambdas = [
        ("lambda=0.25", 0.25),
        ("lambda=0.5", 0.5),
        ("lambda=1", 1.0),
        (f"lambda*={best_lam:.4f}", best_lam),
        ("lambda=1.5", 1.5),
    ]
    ablation_results = {}
    for label, lam_val in ablation_lambdas:
        ablation_results[label] = {
            ds: _eval_bundle(test_bundles[ds], lam_val)["reflect"] for ds in args.datasets
        }
    lm_only_results = {ds: _lm_only_wer(test_bundles[ds]) for ds in args.datasets}

    summary = {
        "best_lambda": best_lam,
        "dev_merged_wer": round(dev_merged_wer, 4),
        "dev_merged_utterances": len(dev_items),
        "dev": dev_results,
        "test": test_results,
        "ablation": ablation_results,
        "lm_only": lm_only_results,
    }
    (args.run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "# REFLECT Full-Scale Evaluation",
        "",
        f"- Merged dev sets: {', '.join(DEV_DATASETS)} ({len(dev_items)} utterances)",
        f"- Tuned $\\lambda^* = {best_lam:.6f}$ (merged dev WER: {dev_merged_wer:.2f}%)",
        "",
        "## Test Results",
        "",
        "| Dataset | 1st | 2nd | Rescoring w/ READ | Rescoring w/ REFLECT | Oracle |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ds in args.datasets:
        r = test_results[ds]
        lines.append(f"| {ds} | {r['1st']} | {r['2nd']} | {r['read']} | {r['reflect']} | {r['oracle']} |")

    lines.extend([
        "",
        "## Lambda Ablation (5 Groups + READ-only & LM-only)",
        "",
        "| Dataset | READ ($\\lambda=0$) | " + " | ".join(lbl for lbl, _ in ablation_lambdas) + " | LM-only ($\\lambda\\to\\infty$) |",
        "|---|---:|" + "---:|" * (len(ablation_lambdas) + 1),
    ])
    for ds in args.datasets:
        row_vals = [test_results[ds]["read"]] + [ablation_results[lbl][ds] for lbl, _ in ablation_lambdas] + [lm_only_results[ds]]
        lines.append(f"| {ds} | " + " | ".join(row_vals) + " |")

    lines.extend([
        "",
        "## Dev Results (at tuned $\\lambda^*$)",
        "",
        "| Dataset | 1st | 2nd | Rescoring w/ READ | Rescoring w/ REFLECT | Oracle |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for ds in DEV_DATASETS:
        r = dev_results[ds]
        lines.append(f"| {ds} | {r['1st']} | {r['2nd']} | {r['read']} | {r['reflect']} | {r['oracle']} |")

    report_path = args.run_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_path.read_text(encoding="utf-8"))


def _tune_lambda(dev_items: list[dict]) -> tuple[float, float]:
    grid = [0.0, *np.geomspace(1e-3, 100.0, 1001).tolist()]
    total_dev_words = sum(x["ref_len"] for x in dev_items)
    best_err = None
    best_lam = 0.0
    for lam in grid:
        scorer = REFLECTScore(lambda_=lam)
        err = 0
        for x in dev_items:
            idx = scorer.select(x["read"], x["lm"])
            err += x["edits"][idx]
        if best_err is None or err < best_err:
            best_err = err
            best_lam = lam
    return best_lam, 100.0 * best_err / total_dev_words


def _lm_only_wer(items: list[dict]) -> str:
    total_w = sum(x["ref_len"] for x in items)
    lm_err = sum(x["edits"][min(range(len(x["texts"])), key=lambda k: x["lm"][k])] for x in items)
    return f"{100 * lm_err / total_w:.2f}"


def run_ablate_context(args):
    read_stage = getattr(args, "read_stage", "read_aligned")
    top1_weight = getattr(args, "top1_weight", 1.0)
    ctx_dev_by_ds = {
        ds: load_nbest_bundle(args.run_dir, ds, args.data, lm_stage="lm", read_stage=read_stage, top1_weight=top1_weight)
        for ds in DEV_DATASETS
    }
    noctx_dev_by_ds = {
        ds: load_nbest_bundle(args.run_dir, ds, args.data, lm_stage="lm_nocontext", read_stage=read_stage, top1_weight=top1_weight)
        for ds in DEV_DATASETS
    }
    ctx_dev_all = [x for ds in DEV_DATASETS for x in ctx_dev_by_ds[ds]]
    noctx_dev_all = [x for ds in DEV_DATASETS for x in noctx_dev_by_ds[ds]]

    lam_ctx, dev_wer_ctx = _tune_lambda(ctx_dev_all)
    lam_noctx, dev_wer_noctx = _tune_lambda(noctx_dev_all)
    # Also compute w/o context dev WER at lam_ctx
    context_scorer = REFLECTScore(lambda_=lam_ctx)
    noctx_dev_at_ctx_err = sum(
        x["edits"][context_scorer.select(x["read"], x["lm"])]
        for x in noctx_dev_all
    )
    dev_wer_noctx_at_ctx = 100.0 * noctx_dev_at_ctx_err / sum(x["ref_len"] for x in noctx_dev_all)

    ctx_test = {
        ds: load_nbest_bundle(args.run_dir, ds, args.data, lm_stage="lm", read_stage=read_stage, top1_weight=top1_weight)
        for ds in args.datasets
    }
    noctx_test = {
        ds: load_nbest_bundle(args.run_dir, ds, args.data, lm_stage="lm_nocontext", read_stage=read_stage, top1_weight=top1_weight)
        for ds in args.datasets
    }

    main_rows = {}
    for ds in args.datasets:
        r_ctx = _eval_bundle(ctx_test[ds], lam_ctx)
        r_noctx_same = _eval_bundle(noctx_test[ds], lam_ctx)
        r_noctx_own = _eval_bundle(noctx_test[ds], lam_noctx)
        delta_own = float(r_ctx["reflect"]) - float(r_noctx_own["reflect"])
        delta_same = float(r_ctx["reflect"]) - float(r_noctx_same["reflect"])
        main_rows[ds] = {
            "1st": r_ctx["1st"],
            "read": r_ctx["read"],
            "w_ctx": r_ctx["reflect"],
            "wo_ctx_same_lam": r_noctx_same["reflect"],
            "wo_ctx_own_lam": r_noctx_own["reflect"],
            "delta_own": f"{delta_own:+.2f}",
            "delta_same": f"{delta_same:+.2f}",
            "lm_only_w_ctx": _lm_only_wer(ctx_test[ds]),
            "lm_only_wo_ctx": _lm_only_wer(noctx_test[ds]),
            "oracle": r_ctx["oracle"],
        }

    fixed_lambdas = [0.25, 0.5, 1.0, 1.5]
    grid_rows = {}
    for ds in args.datasets:
        grid_rows[ds] = {
            "w_ctx": {str(l): _eval_bundle(ctx_test[ds], l)["reflect"] for l in fixed_lambdas},
            "wo_ctx": {str(l): _eval_bundle(noctx_test[ds], l)["reflect"] for l in fixed_lambdas},
        }
        grid_rows[ds]["w_ctx"]["best"] = main_rows[ds]["w_ctx"]
        grid_rows[ds]["wo_ctx"]["best"] = main_rows[ds]["wo_ctx_own_lam"]
        grid_rows[ds]["w_ctx"]["lm_only"] = main_rows[ds]["lm_only_w_ctx"]
        grid_rows[ds]["wo_ctx"]["lm_only"] = main_rows[ds]["lm_only_wo_ctx"]

    dev_rows = {}
    for ds in DEV_DATASETS:
        r_ctx = _eval_bundle(ctx_dev_by_ds[ds], lam_ctx)
        r_noctx_same = _eval_bundle(noctx_dev_by_ds[ds], lam_ctx)
        r_noctx_own = _eval_bundle(noctx_dev_by_ds[ds], lam_noctx)
        dev_rows[ds] = {
            "1st": r_ctx["1st"],
            "read": r_ctx["read"],
            "w_ctx": r_ctx["reflect"],
            "wo_ctx_same_lam": r_noctx_same["reflect"],
            "wo_ctx_own_lam": r_noctx_own["reflect"],
            "lm_only_w_ctx": _lm_only_wer(ctx_dev_by_ds[ds]),
            "lm_only_wo_ctx": _lm_only_wer(noctx_dev_by_ds[ds]),
            "oracle": r_ctx["oracle"],
        }

    summary = {
        "lam_ctx": lam_ctx,
        "dev_wer_ctx": round(dev_wer_ctx, 4),
        "lam_noctx": lam_noctx,
        "dev_wer_noctx": round(dev_wer_noctx, 4),
        "dev_wer_noctx_at_lam_ctx": round(dev_wer_noctx_at_ctx, 4),
        "test": main_rows,
        "dev": dev_rows,
        "grid": grid_rows,
    }
    (args.run_dir / "context_ablation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "# REFLECT Context Ablation (w/ Context vs w/o Context)",
        "",
        f"- Merged dev sets: {', '.join(DEV_DATASETS)} ({len(ctx_dev_all)} utterances)",
        f"- **w/ context**: tuned $\\lambda^*_{{\\text{{ctx}}}} = {lam_ctx:.6f}$ (merged dev WER: **{dev_wer_ctx:.2f}%**)",
        f"- **w/o context**: tuned $\\lambda^*_{{\\text{{no-ctx}}}} = {lam_noctx:.6f}$ (merged dev WER: **{dev_wer_noctx:.2f}%**; at $\\lambda^*_{{\\text{{ctx}}}}$: {dev_wer_noctx_at_ctx:.2f}%)",
        "",
        "## Test Set Comparison (WER %)",
        "",
        f"| Dataset | 1st | READ ($\\lambda=0$) | w/ ctx ($\\lambda^*={lam_ctx:.4f}$) | w/o ctx (same $\\lambda^*$) | w/o ctx (own $\\lambda^*={lam_noctx:.4f}$) | $\\Delta$ (w/ - w/o @ own $\\lambda^*$) | LM-only w/ ctx | LM-only w/o ctx | Oracle |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in args.datasets:
        r = main_rows[ds]
        lines.append(
            f"| {ds} | {r['1st']} | {r['read']} | {r['w_ctx']} | {r['wo_ctx_same_lam']} | {r['wo_ctx_own_lam']} | {r['delta_own']} | {r['lm_only_w_ctx']} | {r['lm_only_wo_ctx']} | {r['oracle']} |"
        )

    lines.extend([
        "",
        "## $\\lambda$ Grid Comparison (w/ ctx vs w/o ctx, WER %)",
        "",
        "| Dataset | Setting | $\\lambda=0.25$ | $\\lambda=0.5$ | $\\lambda=1.0$ | $\\lambda^*$ | $\\lambda=1.5$ | LM-only |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for ds in args.datasets:
        g_c = grid_rows[ds]["w_ctx"]
        g_n = grid_rows[ds]["wo_ctx"]
        lines.append(f"| {ds} | w/ ctx | {g_c['0.25']} | {g_c['0.5']} | {g_c['1.0']} | {g_c['best']} | {g_c['1.5']} | {g_c['lm_only']} |")
        lines.append(f"| {ds} | w/o ctx | {g_n['0.25']} | {g_n['0.5']} | {g_n['1.0']} | {g_n['best']} | {g_n['1.5']} | {g_n['lm_only']} |")

    lines.extend([
        "",
        "## Dev Set Comparison (WER %)",
        "",
        f"| Dataset | 1st | READ | w/ ctx ($\\lambda^*_{{\\text{{ctx}}}}$) | w/o ctx (same $\\lambda^*$) | w/o ctx ($\\lambda^*_{{\\text{{no-ctx}}}}$) | LM-only w/ ctx | LM-only w/o ctx | Oracle |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ds in DEV_DATASETS:
        r = dev_rows[ds]
        lines.append(
            f"| {ds} | {r['1st']} | {r['read']} | {r['w_ctx']} | {r['wo_ctx_same_lam']} | {r['wo_ctx_own_lam']} | {r['lm_only_w_ctx']} | {r['lm_only_wo_ctx']} | {r['oracle']} |"
        )

    out_path = args.run_dir / "context_ablation.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path.read_text(encoding="utf-8"))


def _gated_errors(items: list[dict], *, gamma: float, tau: float, alpha: float) -> int:
    scorer = REFLECTScore()
    errors = 0
    for item in items:
        idx = scorer.select(
            item["read"], item["lm"], lengths=item["lens"], mode="gated",
            gamma=gamma, tau=tau, alpha=alpha,
        )
        errors += item["edits"][idx]
    return errors


def _tune_gated_dev(dev_items: list[dict], *, gamma: float) -> tuple[float, float, float]:
    taus = np.linspace(0.0, 0.08, 161).tolist()
    alphas = np.linspace(0.0, 1.2, 25).tolist()
    total_dev_words = sum(x["ref_len"] for x in dev_items)
    best_err = None
    best_tau = 0.0
    best_alpha = 0.0
    for alpha in alphas:
        # Reuse length-scaled scores across the entire threshold sweep.
        scaled = [
            {**item, "lm": [
                TextPrior.normalize_nll(nll, length, alpha)
                for nll, length in zip(item["lm"], item["lens"], strict=True)
            ]}
            for item in dev_items
        ]
        for tau in taus:
            err = _gated_errors(scaled, gamma=gamma, tau=tau, alpha=0.0)
            if best_err is None or err < best_err:
                best_err = err
                best_tau = tau
                best_alpha = alpha
    assert best_err is not None
    return best_tau, best_alpha, 100.0 * best_err / total_dev_words


def run_ablate_context_gated(args):
    from transformers import AutoTokenizer

    gamma = args.gamma
    read_stage = getattr(args, "read_stage", "read_norm_aligned")
    lm_stage = getattr(args, "lm_stage", "lm")
    noctx_stage = getattr(args, "noctx_stage", "lm_nocontext")
    tok = AutoTokenizer.from_pretrained(args.qwen_dir, local_files_only=True)

    def _build_triplets(ds: str):
        b_ctx = _attach_token_lens(
            load_nbest_bundle(args.run_dir, ds, args.data, lm_stage=lm_stage, read_stage=read_stage, top1_weight=1.0),
            tok,
        )
        b_noctx = _attach_token_lens(
            load_nbest_bundle(args.run_dir, ds, args.data, lm_stage=noctx_stage, read_stage=read_stage, top1_weight=1.0),
            tok,
        )
        b_pmi = []
        for x_c, x_n in zip(b_ctx, b_noctx):
            x_p = dict(x_c)
            # NLL(x|C) - NLL(x) = -(log P(x|C) - log P(x)) = -PMI (lower is better)
            x_p["lm"] = [c - n for c, n in zip(x_c["lm"], x_n["lm"])]
            b_pmi.append(x_p)
        return b_ctx, b_noctx, b_pmi

    dev_ctx, dev_noctx, dev_pmi = [], [], []
    for ds in DEV_DATASETS:
        c, n, p = _build_triplets(ds)
        dev_ctx.extend(c)
        dev_noctx.extend(n)
        dev_pmi.extend(p)

    tau_c, alpha_c, dwer_c = _tune_gated_dev(dev_ctx, gamma=gamma)
    tau_n, alpha_n, dwer_n = _tune_gated_dev(dev_noctx, gamma=gamma)
    tau_p, alpha_p, dwer_p = _tune_gated_dev(dev_pmi, gamma=gamma)

    lines = [
        f"# REFLECT Gated Context Ablation (`{lm_stage}`, fixed $\\gamma={gamma:.2f}$)",
        "",
        f"- Merged dev sets: {', '.join(DEV_DATASETS)} ({len(dev_ctx)} utterances)",
        f"- **w/ ctx** ($\\log P(x\\mid C)$): $\\tau^*={tau_c:.4f}, \\alpha^*={alpha_c:.2f}$ (Dev WER: {dwer_c:.2f}%)",
        f"- **w/o ctx** ($\\log P(x)$): $\\tau^*={tau_n:.4f}, \\alpha^*={alpha_n:.2f}$ (Dev WER: {dwer_n:.2f}%)",
        f"- **PMI** ($\\log P(x\\mid C) - \\log P(x)$): $\\tau^*={tau_p:.4f}, \\alpha^*={alpha_p:.2f}$ (Dev WER: {dwer_p:.2f}%)",
        "",
        "| Dataset | 1st | READ | w/ ctx | w/o ctx | PMI | Oracle |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in args.datasets:
        b_c, b_n, b_p = _build_triplets(ds)
        tw = sum(x["ref_len"] for x in b_c)
        e_1st = sum(x["edits"][0] for x in b_c)
        e_ora = sum(min(x["edits"]) for x in b_c)
        e_read = sum(
            x["edits"][min(range(len(x["read"])), key=lambda k: x["read"][k] * (1.0 - gamma if k == 0 else 1.0))]
            for x in b_c
        )
        e_c = _gated_errors(b_c, gamma=gamma, tau=tau_c, alpha=alpha_c)
        e_n = _gated_errors(b_n, gamma=gamma, tau=tau_n, alpha=alpha_n)
        e_p = _gated_errors(b_p, gamma=gamma, tau=tau_p, alpha=alpha_p)
        lines.append(
            f"| {ds} | {100*e_1st/tw:.2f} | {100*e_read/tw:.2f} | {100*e_c/tw:.2f} | {100*e_n/tw:.2f} | {100*e_p/tw:.2f} | {100*e_ora/tw:.2f} |"
        )
    out_path = args.run_dir / f"context_ablation_gated_{lm_stage}.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path.read_text(encoding="utf-8"))


def run_evaluate_gated(args):
    from transformers import AutoTokenizer

    gamma = args.gamma  # Fixed paper value: 0.05 (0.95x top-1 READ bias)
    tok = AutoTokenizer.from_pretrained(args.qwen_dir, local_files_only=True)

    dev_items = []
    for ds in DEV_DATASETS:
        dev_items.extend(
            _attach_token_lens(
                load_nbest_bundle(args.run_dir, ds, args.data, lm_stage=args.lm_stage, read_stage=args.read_stage, top1_weight=1.0),
                tok,
            )
        )

    best_tau, best_alpha, dev_wer = _tune_gated_dev(dev_items, gamma=gamma)

    lines = [
        f"# REFLECT Gated Evaluation (`{args.lm_stage}`, fixed $\\gamma={gamma:.2f}$)",
        "",
        f"- Merged dev sets: {', '.join(DEV_DATASETS)} ({len(dev_items)} utterances)",
        f"- Tuned $\\tau^* = {best_tau:.4f}$, $\\alpha^* = {best_alpha:.2f}$ (merged dev WER: {dev_wer:.2f}%)",
        "",
        "## Table 1 Results",
        "",
        "| Dataset | 1st | 2nd | Rescoring w/ READ | Rescoring w/ REFLECT | Oracle |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    test_bundles = {}
    for ds in args.datasets:
        bundle = _attach_token_lens(
            load_nbest_bundle(args.run_dir, ds, args.data, lm_stage=args.lm_stage, read_stage=args.read_stage, top1_weight=1.0),
            tok,
        )
        test_bundles[ds] = bundle
        total_w = sum(x["ref_len"] for x in bundle)
        first_err = sum(x["edits"][0] for x in bundle)
        sec_items = [x for x in bundle if len(x["texts"]) >= 2]
        sec_w = sum(x["ref_len"] for x in sec_items)
        sec_err = sum(x["edits"][1] for x in sec_items)
        ora_err = sum(min(x["edits"]) for x in bundle)
        read_err = sum(
            x["edits"][min(range(len(x["read"])), key=lambda k: x["read"][k] * (1.0 - gamma if k == 0 else 1.0))]
            for x in bundle
        )
        ref_err = _gated_errors(bundle, gamma=gamma, tau=best_tau, alpha=best_alpha)
        lines.append(
            f"| {ds} | {100*first_err/total_w:.2f} | {100*sec_err/sec_w:.2f} | {100*read_err/total_w:.2f} | {100*ref_err/total_w:.2f} | {100*ora_err/total_w:.2f} |"
        )

    # Tau ablation at fixed gamma=0.05 and tuned alpha*
    tau_dense = [
        0.05 + (0.08 - 0.05) * i / 11
        for i in range(1, 11)
    ]
    tau_grid = [
        ("READ ($\\tau=0$)", 0.0),
        ("$\\tau=0.01$", 0.01),
        ("$\\tau=0.03$", 0.03),
        ("$\\tau=0.05$", 0.05),
        *[(f"$\\tau={tv:.4f}$", tv) for tv in tau_dense],
        (f"$\\tau^*={best_tau:.4f}$", best_tau),
        ("$\\tau=0.08$", 0.08),
        ("$\\tau=0.10$", 0.10),
        ("$\\tau\\to\\infty$", 1e9),
    ]
    lines.extend([
        "",
        f"## $\\tau$ Ablation (fixed $\\gamma={gamma:.2f}, \\alpha^*={best_alpha:.2f}$)",
        "",
        "| Dataset | " + " | ".join(lbl for lbl, _ in tau_grid) + " |",
        "|---|" + "---:|" * len(tau_grid),
    ])
    for ds in args.datasets:
        bundle = test_bundles[ds]
        total_w = sum(x["ref_len"] for x in bundle)
        vals = []
        for _, tv in tau_grid:
            err = _gated_errors(bundle, gamma=gamma, tau=tv, alpha=best_alpha)
            vals.append(f"{100*err/total_w:.2f}")
        lines.append(f"| {ds} | " + " | ".join(vals) + " |")

    out_path = args.run_dir / f"report_gated_{args.lm_stage}.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATA_ROOT)
    parser.add_argument("--run-dir", type=Path, default=config.TABLE1_RUN_DIR)
    parser.add_argument("--dataset", action="append", dest="datasets", choices=ALL_DATASETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    p_nb = sub.add_parser("nbest")
    p_nb.add_argument("--whisper-dir", default=config.DEFAULT_WHISPER_DIR)
    p_rd = sub.add_parser("read")
    p_rd.add_argument("--cosyvoice-dir", default=config.DEFAULT_COSYVOICE_DIR)
    p_rd.add_argument("--normalize", action="store_true", help="Apply HyPoradise preprocessing before CosyVoice2 scoring (writes read_norm_aligned.*.jsonl)")
    p_lm = sub.add_parser("lm")
    p_lm.add_argument("--qwen-dir", default=config.DEFAULT_QWEN_DIR)
    p_lm.add_argument("--model-family", choices=("qwen2", "qwen3"), default="qwen2")
    p_lm.add_argument("--no-context", action="store_true", help="Score text prior without preceding context (writes lm_nocontext.*.jsonl)")
    p_lm.add_argument("--lm-stage", default=None, help="Custom output stage name (e.g. lm_qwen25_3b)")
    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--read-stage", type=config.aligned_read_stage, default="read")
    p_ev.add_argument("--lm-stage", default="lm")
    p_ev.add_argument("--top1-weight", type=float, default=1.0)
    p_ev.add_argument("--length-alpha", type=float, default=None, help="Optional LM length scaling exponent alpha")
    p_ev.add_argument("--qwen-dir", default=config.DEFAULT_QWEN_DIR)
    p_eg = sub.add_parser(
        "evaluate-gated",
        help="Independent acoustic gate (fixed gamma=0.05) + LM length scaling alpha + tau ablation",
    )
    p_eg.add_argument("--read-stage", type=config.aligned_read_stage, default="read_norm")
    p_eg.add_argument("--lm-stage", default="lm_qwen25_7b")
    p_eg.add_argument("--qwen-dir", default=config.DEFAULT_QWEN_DIR)
    p_eg.add_argument("--gamma", type=float, default=0.05)
    p_ab = sub.add_parser("ablate-context")
    p_ab.add_argument("--read-stage", type=config.aligned_read_stage, default="read")
    p_ab.add_argument("--lm-stage", default="lm")
    p_ab.add_argument("--noctx-stage", default="lm_nocontext")
    p_ab.add_argument("--top1-weight", type=float, default=1.0)
    p_ab.add_argument("--gated", action="store_true", help="Use fixed gamma=0.05 independent acoustic gate + length scaling + PMI")
    p_ab.add_argument("--gamma", type=float, default=0.05)
    p_ab.add_argument("--qwen-dir", default=config.DEFAULT_QWEN_DIR)
    args = parser.parse_args()
    if not args.datasets:
        evaluating = args.command in {"evaluate", "evaluate-gated", "ablate-context"}
        args.datasets = TEST_DATASETS if evaluating else DEV_DATASETS
    if args.command == "prepare":
        print(json.dumps(prepare_dev_manifests(args.data), indent=2))
    elif args.command == "nbest":
        run_nbest(args)
    elif args.command == "read":
        run_read(args)
    elif args.command == "lm":
        run_lm(args)
    elif args.command == "evaluate":
        run_evaluate(args)
    elif args.command == "evaluate-gated":
        run_evaluate_gated(args)
    elif args.command == "ablate-context":
        if args.gated:
            run_ablate_context_gated(args)
        else:
            run_ablate_context(args)


if __name__ == "__main__":
    main()

