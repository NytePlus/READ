"""Full-scale REFLECT rescoring: tune lambda on merged dev, evaluate on LS-clean/LS-other/TEDLIUM3-test."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from data.corpora import SAMPLE_RATE, _decode_audio, _librispeech_rows, _tedlium_rows
from eval.wer import edits, words
from model.audio import Audio

DEV_DATASETS = ("LS-dev-clean", "LS-dev-other", "TEDLIUM3-dev")
TEST_DATASETS = ("LS-clean", "LS-other", "TEDLIUM3-test", "SWBD-test", "SPGI-val")
ALL_DATASETS = DEV_DATASETS + TEST_DATASETS

DEFAULT_DATA_ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/data")
DEFAULT_RUN_DIR = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/exp/results/reflect-full")
DEFAULT_WHISPER_DIR = "/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/weights/whisper"
DEFAULT_COSYVOICE_DIR = "/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/weights/CosyVoice2-0.5B"
DEFAULT_QWEN_DIR = (
    "/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/"
    ".worktrees/refine-audio-text-abstractions/.cache/huggingface/hub/"
    "models--Qwen--Qwen2-0.5B/snapshots/91d2aff3f957f99e4c74c962f2f408dcc88a18d8"
)


def prepare_dev_manifests(data_root: Path) -> dict[str, int]:
    librispeech_root = data_root / "LibriSpeech"
    tedlium_root = data_root / "TEDLIUM_release-3"
    corpora = {
        "LS-dev-clean": _librispeech_rows(librispeech_root / "dev-clean", data_root),
        "LS-dev-other": _librispeech_rows(librispeech_root / "dev-other", data_root),
        "TEDLIUM3-dev": _tedlium_rows(tedlium_root / "legacy" / "dev", data_root),
    }
    counts = {}
    for name, rows in corpora.items():
        entries = list(rows)
        if len({r["id"] for r in entries}) != len(entries):
            raise ValueError(f"{name}: duplicate utterance IDs")
        dest = data_root / f"{name}.jsonl"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=data_root, delete=False) as f:
            tmp = Path(f.name)
            try:
                for row in entries:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        counts[name] = len(entries)
    return counts


def load_manifest(dataset: str, data_root: Path) -> list[dict]:
    manifest = data_root / f"{dataset}.jsonl"
    with manifest.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_corpus(
    dataset: str,
    data_root: Path,
    *,
    shard_index: int = 0,
    num_shards: int = 1,
    exclude_ids: set[str] | None = None,
):
    rows = load_manifest(dataset, data_root)
    last_path = None
    recording = None
    for idx, row in enumerate(rows):
        if idx % num_shards != shard_index:
            continue
        if exclude_ids and row["id"] in exclude_ids:
            continue
        path = data_root / row["audio"]
        if path != last_path:
            recording = _decode_audio(path)
            last_path = path
        waveform = recording
        if "start" in row:
            start = round(row["start"] * SAMPLE_RATE)
            end = round(row["end"] * SAMPLE_RATE)
            if 0 < end - len(recording) <= 160:
                end = len(recording)
            waveform = recording[start:end].clone()
        yield row["id"], Audio(waveform, SAMPLE_RATE), row["text"]


def rows_at(run_dir: Path, dataset: str, stage: str) -> dict[str, dict]:
    rows = {}
    for file in sorted((run_dir / dataset).glob(f"{stage}.*.jsonl")):
        with file.open(encoding="utf-8") as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError(f"Duplicate {dataset} ID {row['id']} in {stage}")
                rows[row["id"]] = row
    return rows


@contextmanager
def shard_writer(run_dir: Path, dataset: str, stage: str, shard_index: int, num_shards: int):
    path = run_dir / dataset / f"{stage}.{shard_index}-of-{num_shards}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        seen = set()
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            seen.add(json.loads(line)["id"])

        def write(row: dict):
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
            stream.flush()

        yield seen, write


def build_contexts(dataset: str, data_root: Path) -> dict[str, str]:
    """Consecutive earlier GT transcripts in the same chapter/talk/conversation/call."""
    rows = load_manifest(dataset, data_root)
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
            parts = uid.split("-")
            group = f"{parts[0]}-{parts[1]}"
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
    from eval.scoring import READScore
    from eval.table1 import normalize_candidate
    from model.probability.cosyvoice import CosyVoice2AudioGivenText

    use_norm = getattr(args, "normalize", False)
    stage = "read_norm" if use_norm else "read"
    scorer = READScore(CosyVoice2AudioGivenText(args.cosyvoice_dir, device=args.device))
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
                scoring_texts = [normalize_candidate(t, "en") for t in texts] if use_norm else texts
                cache = {}
                scores = []
                for t in scoring_texts:
                    if t not in cache:
                        cache[t] = float(scorer.score(audio, text=t))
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
    no_context = getattr(args, "no_context", False)
    stage = getattr(args, "lm_stage", None) or ("lm_nocontext" if no_context else "lm")
    for dataset in args.datasets:
        nbest = rows_at(args.run_dir, dataset, "nbest")
        if not nbest:
            raise RuntimeError(f"Missing nbest predictions for {dataset}")
        manifest = load_manifest(dataset, args.data)
        contexts = None if no_context else build_contexts(dataset, args.data)
        with shard_writer(args.run_dir, dataset, stage, args.shard_index, args.num_shards) as (seen, write):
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
                        if not t:
                            cache[t] = 0.0
                        else:
                            lp = prior.log_probs(t, context=ctx, include_eos=False)
                            cache[t] = float(-lp.sum())
                    nlls.append(cache[t])
                write({"id": uid, "context_text_nll": nlls})
                count += 1
                if count % 200 == 0:
                    print(f"[{stage}] {dataset} shard {args.shard_index}/{args.num_shards}: {count}", flush=True)
        print(f"[{stage}] {dataset} shard {args.shard_index}/{args.num_shards}: DONE", flush=True)


def _load_dataset_bundle(
    run_dir: Path,
    dataset: str,
    data_root: Path,
    *,
    lm_stage: str = "lm",
    read_stage: str = "read",
    top1_weight: float = 1.0,
):
    manifest = load_manifest(dataset, data_root)
    nbest = rows_at(run_dir, dataset, "nbest")
    read_rows = rows_at(run_dir, dataset, read_stage)
    if not read_rows and read_stage == "read":
        read_rows = rows_at(run_dir, dataset, "table1")
    lm_rows = rows_at(run_dir, dataset, lm_stage)
    expected = len(manifest)
    if len(nbest) != expected or len(read_rows) != expected or len(lm_rows) != expected:
        raise RuntimeError(
            f"{dataset} incomplete: expected={expected}, nbest={len(nbest)}, {read_stage}={len(read_rows)}, {lm_stage}={len(lm_rows)}"
        )
    items = []
    for row in manifest:
        uid = row["id"]
        texts = nbest[uid]["texts"]
        raw_read = read_rows[uid]["scores"]
        read_scores = [s * (top1_weight if k == 0 else 1.0) for k, s in enumerate(raw_read)]
        lm_scores = lm_rows[uid]["context_text_nll"]
        if not (len(texts) == len(read_scores) == len(lm_scores)):
            raise ValueError(f"{dataset}/{uid}: length mismatch")
        ref = nbest[uid]["reference"]
        ref_w = words(ref)
        cand_edits = [edits(ref_w, words(t)) for t in texts]
        items.append({
            "id": uid,
            "ref_len": len(ref_w),
            "texts": texts,
            "read": read_scores,
            "lm": lm_scores,
            "edits": cand_edits,
        })
    return items


def _eval_bundle(items: list[dict], lam: float) -> dict:
    total_words = sum(x["ref_len"] for x in items)
    first_err = sum(x["edits"][0] for x in items)
    second_items = [x for x in items if len(x["texts"]) >= 2]
    second_words = sum(x["ref_len"] for x in second_items)
    second_err = sum(x["edits"][1] for x in second_items)
    oracle_err = sum(min(x["edits"]) for x in items)
    read_err = 0
    reflect_err = 0
    for x in items:
        r_idx = min(range(len(x["texts"])), key=lambda k: x["read"][k])
        read_err += x["edits"][r_idx]
        f_idx = min(range(len(x["texts"])), key=lambda k: x["read"][k] + lam * x["lm"][k])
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
    read_stage = getattr(args, "read_stage", "read")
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
            x["lm"] = [x["lm"][k] / (x["lens"][k] ** length_alpha) for k in range(len(x["lm"]))]
        return bundle

    dev_items = []
    dev_by_ds = {}
    for ds in DEV_DATASETS:
        bundle = _maybe_scale_lm(
            _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage=lm_stage, read_stage=read_stage, top1_weight=top1_weight)
        )
        dev_by_ds[ds] = bundle
        dev_items.extend(bundle)

    grid = [0.0, *np.geomspace(1e-3, 100.0, 1001).tolist()]
    total_dev_words = sum(x["ref_len"] for x in dev_items)
    best_err = None
    best_lam = 0.0
    for lam in grid:
        err = 0
        for x in dev_items:
            idx = min(range(len(x["texts"])), key=lambda k: x["read"][k] + lam * x["lm"][k])
            err += x["edits"][idx]
        if best_err is None or err < best_err:
            best_err = err
            best_lam = lam

    dev_merged_wer = 100.0 * best_err / total_dev_words
    dev_results = {ds: _eval_bundle(dev_by_ds[ds], best_lam) for ds in DEV_DATASETS}
    test_bundles = {
        ds: _maybe_scale_lm(
            _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage=lm_stage, read_stage=read_stage, top1_weight=top1_weight)
        )
        for ds in TEST_DATASETS
    }
    test_results = {ds: _eval_bundle(test_bundles[ds], best_lam) for ds in TEST_DATASETS}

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
            ds: _eval_bundle(test_bundles[ds], lam_val)["reflect"] for ds in TEST_DATASETS
        }
    lm_only_results = {}
    for ds in TEST_DATASETS:
        items = test_bundles[ds]
        total_w = sum(x["ref_len"] for x in items)
        lm_err = sum(x["edits"][min(range(len(x["texts"])), key=lambda k: x["lm"][k])] for x in items)
        lm_only_results[ds] = f"{100 * lm_err / total_w:.2f}"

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
    for ds in TEST_DATASETS:
        r = test_results[ds]
        lines.append(f"| {ds} | {r['1st']} | {r['2nd']} | {r['read']} | {r['reflect']} | {r['oracle']} |")

    lines.extend([
        "",
        "## Lambda Ablation (5 Groups + READ-only & LM-only)",
        "",
        "| Dataset | READ ($\\lambda=0$) | " + " | ".join(lbl for lbl, _ in ablation_lambdas) + " | LM-only ($\\lambda\\to\\infty$) |",
        "|---|---:|" + "---:|" * (len(ablation_lambdas) + 1),
    ])
    for ds in TEST_DATASETS:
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
        err = 0
        for x in dev_items:
            idx = min(range(len(x["texts"])), key=lambda k: x["read"][k] + lam * x["lm"][k])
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
    read_stage = getattr(args, "read_stage", "read")
    top1_weight = getattr(args, "top1_weight", 1.0)
    ctx_dev_by_ds = {
        ds: _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage="lm", read_stage=read_stage, top1_weight=top1_weight)
        for ds in DEV_DATASETS
    }
    noctx_dev_by_ds = {
        ds: _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage="lm_nocontext", read_stage=read_stage, top1_weight=top1_weight)
        for ds in DEV_DATASETS
    }
    ctx_dev_all = [x for ds in DEV_DATASETS for x in ctx_dev_by_ds[ds]]
    noctx_dev_all = [x for ds in DEV_DATASETS for x in noctx_dev_by_ds[ds]]

    lam_ctx, dev_wer_ctx = _tune_lambda(ctx_dev_all)
    lam_noctx, dev_wer_noctx = _tune_lambda(noctx_dev_all)
    # Also compute w/o context dev WER at lam_ctx
    noctx_dev_at_ctx_err = sum(
        x["edits"][min(range(len(x["texts"])), key=lambda k: x["read"][k] + lam_ctx * x["lm"][k])]
        for x in noctx_dev_all
    )
    dev_wer_noctx_at_ctx = 100.0 * noctx_dev_at_ctx_err / sum(x["ref_len"] for x in noctx_dev_all)

    ctx_test = {
        ds: _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage="lm", read_stage=read_stage, top1_weight=top1_weight)
        for ds in TEST_DATASETS
    }
    noctx_test = {
        ds: _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage="lm_nocontext", read_stage=read_stage, top1_weight=top1_weight)
        for ds in TEST_DATASETS
    }

    main_rows = {}
    for ds in TEST_DATASETS:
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
    for ds in TEST_DATASETS:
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
    for ds in TEST_DATASETS:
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
    for ds in TEST_DATASETS:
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


def _pick_independent_gated(item: dict, *, gamma: float, tau: float, alpha: float) -> int:
    """Fixed gamma=0.05 independent acoustic gate + LM length scaling alpha.

    1. Acoustic bypass: if any non-top1 candidate beats top-1 on raw READ by > gamma
       (i.e. R_k < (1 - gamma) * R_0), trust acoustic READ directly without invoking the LM.
    2. Otherwise, top-1 is the minimum under the paper's 0.95x READ prior (r_0 = (1 - gamma) * R_0).
       Form the acoustically indistinguishable set
       S_tau = {0} U {k >= 1 : R_k <= (1 + tau) * (1 - gamma) * R_0}
       and pick argmin_{k in S_tau} LM_k / L_k^alpha.
    """
    raw_read = item["read"]
    r0_adj = (1.0 - gamma) * raw_read[0]
    best_k = min(range(len(raw_read)), key=lambda k: raw_read[k])
    if best_k != 0 and raw_read[best_k] < r0_adj:
        return best_k
    threshold = r0_adj * (1.0 + tau)
    admissible = [0] + [k for k in range(1, len(raw_read)) if raw_read[k] <= threshold]
    if len(admissible) == 1:
        return 0
    return min(admissible, key=lambda k: item["lm"][k] / (item["lens"][k] ** alpha))


def _tune_gated_dev(dev_items: list[dict], *, gamma: float) -> tuple[float, float, float]:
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
            gated_dev.append((ratios, x["lm"], x["lens"], x["edits"]))

    taus = np.linspace(0.0, 0.08, 161).tolist()
    alphas = np.linspace(0.0, 1.2, 25).tolist()
    total_dev_words = sum(x["ref_len"] for x in dev_items)
    best_err = None
    best_tau = 0.0
    best_alpha = 0.0
    for alpha in alphas:
        scaled = [
            (ratios, [lm[k] / (lens[k] ** alpha) for k in range(len(lm))], edits)
            for ratios, lm, lens, edits in gated_dev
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


def run_ablate_context_gated(args):
    from transformers import AutoTokenizer

    gamma = args.gamma
    read_stage = getattr(args, "read_stage", "read_norm")
    lm_stage = getattr(args, "lm_stage", "lm")
    noctx_stage = getattr(args, "noctx_stage", "lm_nocontext")
    tok = AutoTokenizer.from_pretrained(args.qwen_dir, local_files_only=True)

    def _build_triplets(ds: str):
        b_ctx = _attach_token_lens(
            _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage=lm_stage, read_stage=read_stage, top1_weight=1.0),
            tok,
        )
        b_noctx = _attach_token_lens(
            _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage=noctx_stage, read_stage=read_stage, top1_weight=1.0),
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
    for ds in TEST_DATASETS:
        b_c, b_n, b_p = _build_triplets(ds)
        tw = sum(x["ref_len"] for x in b_c)
        e_1st = sum(x["edits"][0] for x in b_c)
        e_ora = sum(min(x["edits"]) for x in b_c)
        e_read = sum(
            x["edits"][min(range(len(x["read"])), key=lambda k: x["read"][k] * (1.0 - gamma if k == 0 else 1.0))]
            for x in b_c
        )
        e_c = sum(x["edits"][_pick_independent_gated(x, gamma=gamma, tau=tau_c, alpha=alpha_c)] for x in b_c)
        e_n = sum(x["edits"][_pick_independent_gated(x, gamma=gamma, tau=tau_n, alpha=alpha_n)] for x in b_n)
        e_p = sum(x["edits"][_pick_independent_gated(x, gamma=gamma, tau=tau_p, alpha=alpha_p)] for x in b_p)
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
    eval_test_datasets = tuple(args.datasets) if args.datasets != list(DEV_DATASETS) else TEST_DATASETS

    dev_items = []
    for ds in DEV_DATASETS:
        dev_items.extend(
            _attach_token_lens(
                _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage=args.lm_stage, read_stage=args.read_stage, top1_weight=1.0),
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
    for ds in eval_test_datasets:
        bundle = _attach_token_lens(
            _load_dataset_bundle(args.run_dir, ds, args.data, lm_stage=args.lm_stage, read_stage=args.read_stage, top1_weight=1.0),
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
        ref_err = sum(x["edits"][_pick_independent_gated(x, gamma=gamma, tau=best_tau, alpha=best_alpha)] for x in bundle)
        lines.append(
            f"| {ds} | {100*first_err/total_w:.2f} | {100*sec_err/sec_w:.2f} | {100*read_err/total_w:.2f} | {100*ref_err/total_w:.2f} | {100*ora_err/total_w:.2f} |"
        )

    # Tau ablation at fixed gamma=0.05 and tuned alpha*
    tau_grid = [
        ("READ ($\\tau=0$)", 0.0),
        ("$\\tau=0.01$", 0.01),
        ("$\\tau=0.03$", 0.03),
        ("$\\tau=0.05$", 0.05),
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
    for ds in eval_test_datasets:
        bundle = test_bundles[ds]
        total_w = sum(x["ref_len"] for x in bundle)
        vals = []
        for _, tv in tau_grid:
            err = sum(x["edits"][_pick_independent_gated(x, gamma=gamma, tau=tv, alpha=best_alpha)] for x in bundle)
            vals.append(f"{100*err/total_w:.2f}")
        lines.append(f"| {ds} | " + " | ".join(vals) + " |")

    out_path = args.run_dir / f"report_gated_{args.lm_stage}.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--dataset", action="append", dest="datasets", choices=ALL_DATASETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    p_nb = sub.add_parser("nbest")
    p_nb.add_argument("--whisper-dir", default=DEFAULT_WHISPER_DIR)
    p_rd = sub.add_parser("read")
    p_rd.add_argument("--cosyvoice-dir", default=DEFAULT_COSYVOICE_DIR)
    p_rd.add_argument("--normalize", action="store_true", help="Apply normalize_candidate before CosyVoice2 scoring (writes read_norm.*.jsonl)")
    p_lm = sub.add_parser("lm")
    p_lm.add_argument("--qwen-dir", default=DEFAULT_QWEN_DIR)
    p_lm.add_argument("--model-family", choices=("qwen2", "qwen3"), default="qwen2")
    p_lm.add_argument("--no-context", action="store_true", help="Score text prior without preceding context (writes lm_nocontext.*.jsonl)")
    p_lm.add_argument("--lm-stage", default=None, help="Custom output stage name (e.g. lm_qwen25_3b)")
    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--read-stage", default="read")
    p_ev.add_argument("--lm-stage", default="lm")
    p_ev.add_argument("--top1-weight", type=float, default=1.0)
    p_ev.add_argument("--length-alpha", type=float, default=None, help="Optional LM length scaling exponent alpha")
    p_ev.add_argument("--qwen-dir", default=DEFAULT_QWEN_DIR)
    p_eg = sub.add_parser(
        "evaluate-gated",
        help="Independent acoustic gate (fixed gamma=0.05) + LM length scaling alpha + tau ablation",
    )
    p_eg.add_argument("--read-stage", default="read_norm")
    p_eg.add_argument("--lm-stage", default="lm_qwen25_7b")
    p_eg.add_argument("--qwen-dir", default=DEFAULT_QWEN_DIR)
    p_eg.add_argument("--gamma", type=float, default=0.05)
    p_ab = sub.add_parser("ablate-context")
    p_ab.add_argument("--read-stage", default="read")
    p_ab.add_argument("--lm-stage", default="lm")
    p_ab.add_argument("--noctx-stage", default="lm_nocontext")
    p_ab.add_argument("--top1-weight", type=float, default=1.0)
    p_ab.add_argument("--gated", action="store_true", help="Use fixed gamma=0.05 independent acoustic gate + length scaling + PMI")
    p_ab.add_argument("--gamma", type=float, default=0.05)
    p_ab.add_argument("--qwen-dir", default=DEFAULT_QWEN_DIR)
    args = parser.parse_args()
    args.datasets = args.datasets or list(DEV_DATASETS)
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

