"""Segment-level REFLECT (Table 2) combining NextFrameGivenText (READ) + NextTokenPrior (LM).

Strictly controls variables with Table 2 (READ Seg.):
- Same 4 ASR systems: large-v3, medium, nemo, omni. Optional --llm-dir adds a post-edit.
- Same CosyVoice2 frame-level NLL + monotonic attention alignment + segment boundaries
- Same corpus-level base system selection (min corpus READ NLL)
- LM default scores p(x|c), with c constructed identically to Table 1
- --no-context provides the p(x) context ablation
- Canonical eval/wer.py scoring (en / zh-en)
- Hyperparameters tuned ONLY on merged dev sets (LS-dev-clean, LS-dev-other, TEDLIUM3-dev)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from data.corpora import DATASET_LANGUAGES, load_corpus
from eval.lexical import adjusted_costs
from eval.postedit import export_hypotheses, load_candidates, stage_name
from eval.scoring import READScore
from eval.segments import extract_segments, word_spans
from eval.wer import edits, wer, words
from model.audio import Audio
from exp.reflect_table1 import (
    DEFAULT_COSYVOICE_DIR,
    DEFAULT_DATA_ROOT,
    DEFAULT_QWEN_DIR,
    DEFAULT_WHISPER_DIR,
    DEV_DATASETS,
    iter_corpus,
    load_manifest,
    rows_at,
    build_contexts,
)

SYSTEMS = ("large-v3", "medium", "nemo", "omni")
TABLE2_TEST_DATASETS = (
    "LS-clean",
    "LS-other",
    "ASRU-test",
    "TALCS-test",
    "SWBD-test",
    "TEDLIUM3-test",
    "SPGI-val",
)
ALL_DATASETS = DEV_DATASETS + TABLE2_TEST_DATASETS

DEFAULT_PRED_DIR = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/exp/results/predictions-selected")
DEFAULT_RUN_DIR = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/exp/results/reflect-table2")
NEMO_CHECKPOINT = "/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/weights/nemo/stt_en_fastconformer_transducer_large.nemo"
OMNI_CHECKPOINT = "/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/weights/qwen-omni-7b"


def _lang_for(dataset: str) -> str:
    if dataset in DEV_DATASETS:
        return "en"
    return DATASET_LANGUAGES.get(dataset, "en")


def _normalize_for_lm(text: str, lang: str = "en") -> str:
    """Normalize ASR style (casing/punctuation) so Whisper & NeMo/Omni are scored fairly by LM."""
    if not text:
        return ""
    if lang == "zh-en":
        # Keep Chinese chars, ASCII alphanumerics, apostrophes, and single spaces
        cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9'\s]", " ", text)
        return re.sub(r"\s+", " ", cleaned).strip().lower()
    # English: lowercase, keep letters/digits/apostrophes
    cleaned = re.sub(r"[^A-Za-z0-9'\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _group_and_sort_key(dataset: str, uid: str) -> tuple[str, tuple]:
    if dataset.startswith("SWBD"):
        parts = uid.split("_")
        grp = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else uid
        nums = [int(p) for p in parts[2:] if p.isdigit()]
        return grp, tuple(nums) if nums else (uid,)
    if dataset.startswith("SPGI"):
        folder, seg = uid.rsplit("-", 1) if "-" in uid else (uid, "0")
        return folder, (int(seg) if seg.isdigit() else 0, uid)
    if dataset.startswith("TEDLIUM3"):
        grp = uid.rsplit("-", 1)[0] if "-" in uid else uid
        return grp, (uid,)
    if dataset.startswith("ASRU") or dataset.startswith("TALCS"):
        # Group by speaker / recording prefix if separated by '_' or '-'
        parts = re.split(r"[_-]", uid)
        grp = "_".join(parts[:2]) if len(parts) >= 3 else parts[0]
        return grp, (uid,)
    parts = uid.split("-")
    grp = f"{parts[0]}-{parts[1]}" if len(parts) >= 2 else uid
    return grp, (uid,)


def _load_refs(run_dir: Path, pred_dir: Path, data_root: Path, dataset: str) -> dict[str, str]:
    if dataset in DEV_DATASETS:
        return {it["id"]: it["text"] for it in load_manifest(dataset, data_root)}
    src = rows_at(_resolve_asr_dir(run_dir, pred_dir, dataset, SYSTEMS[0]), dataset, SYSTEMS[0])
    return {uid: r["reference"] for uid, r in src.items()}


def _iter_audio(data_root: Path, dataset: str, shard_index: int, num_shards: int, seen: set[str]):
    if dataset in DEV_DATASETS:
        for uid, audio_obj, ref in iter_corpus(
            dataset, data_root, shard_index=shard_index, num_shards=num_shards, exclude_ids=seen
        ):
            yield uid, audio_obj.waveform, audio_obj.sample_rate, ref
    else:
        yield from load_corpus(
            dataset, data_root, shard_index=shard_index, num_shards=num_shards, exclude_ids=seen
        )


def _resolve_asr_dir(run_dir: Path, pred_dir: Path, dataset: str, system: str) -> Path:
    if (run_dir / dataset).is_dir() and list((run_dir / dataset).glob(f"{system}.*.jsonl")):
        return run_dir
    return pred_dir


def _load_asr_rows(run_dir: Path, pred_dir: Path, dataset: str) -> list[dict[str, dict]]:
    return [rows_at(_resolve_asr_dir(run_dir, pred_dir, dataset, s), dataset, s) for s in SYSTEMS]


def _stage_writer(run_dir: Path, dataset: str, stage: str, shard_index: int, num_shards: int):
    out_dir = run_dir / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stage}.{shard_index}-of-{num_shards}.jsonl"
    seen: set[str] = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    seen.add(json.loads(line)["id"])
                except Exception:
                    pass
    return path, seen


@torch.inference_mode()
def run_asr(args):
    import inspect

    from model.backends.nemo import NeMoASR
    from model.backends.qwen_omni import QwenOmniASR
    from model.backends.whisper import WhisperASR

    system = args.system
    model = None
    loaded_lang = None
    for dataset in args.datasets:
        lang = _lang_for(dataset)
        if model is None:
            if system in ("large-v3", "medium"):
                w_lang = "zh" if lang == "zh-en" else lang
                init_prompt = "以下是普通话的句子。" if lang in ("zh", "zh-en") else None
                sig = inspect.signature(WhisperASR.__init__).parameters
                kw = {"device": args.device, "download_root": args.whisper_dir}
                if "language" in sig:
                    kw["language"] = w_lang
                if "initial_prompt" in sig and init_prompt is not None:
                    kw["initial_prompt"] = init_prompt
                model = WhisperASR(system, **kw)
            elif system == "nemo":
                model = NeMoASR(args.nemo_model, device=args.device)
            elif system == "omni":
                device = "auto" if args.device == "cuda" else args.device
                model = QwenOmniASR(args.omni_model, device=device)
            else:
                raise ValueError(f"Unknown system: {system}")
            loaded_lang = lang
        elif lang != loaded_lang:
            if hasattr(model, "language"):
                model.language = "zh" if lang == "zh-en" else lang
            if hasattr(model, "initial_prompt"):
                model.initial_prompt = "以下是普通话的句子。" if lang in ("zh", "zh-en") else None
            loaded_lang = lang

        out_path, seen = _stage_writer(args.run_dir, dataset, system, args.shard_index, args.num_shards)
        done = 0
        with out_path.open("a", encoding="utf-8") as fh:
            for uid, wav, sr, ref in _iter_audio(args.data, dataset, args.shard_index, args.num_shards, seen):
                texts = model.asr(Audio(wav, sr), n_best=1)
                if not texts:
                    raise RuntimeError(f"No transcription returned for {dataset}/{uid}")
                fh.write(json.dumps({"id": uid, "reference": ref, "texts": list(texts)}, ensure_ascii=False) + "\n")
                done += 1
                if done % 50 == 0:
                    fh.flush()
            fh.flush()
        print(f"[asr/{system}] {dataset} shard {args.shard_index}/{args.num_shards}: wrote {done} rows (skipped {len(seen)})", flush=True)


@torch.inference_mode()
def run_segments(args):
    from model.probability.cosyvoice import CosyVoice2AudioGivenText

    llm_dir = getattr(args, "llm_dir", None)
    model = CosyVoice2AudioGivenText(args.cosyvoice_dir, device=args.device)
    scorer = READScore(model)
    for dataset in args.datasets:
        sources = _load_asr_rows(args.run_dir, args.pred_dir, dataset)
        if llm_dir:
            sources.append(load_candidates(llm_dir, dataset, sources))
        stage = stage_name("segments", llm_dir, dataset)
        out_path, seen = _stage_writer(args.run_dir, dataset, stage, args.shard_index, args.num_shards)
        done = 0
        with out_path.open("a", encoding="utf-8") as fh:
            for uid, wav, sr, _ in _iter_audio(args.data, dataset, args.shard_index, args.num_shards, seen):
                if any(uid not in src for src in sources):
                    continue
                audio_obj = Audio(wav, sr)
                scored = []
                totals = []
                for src in sources:
                    hyp = src[uid]["texts"][0]
                    nll, attention, pieces = scorer.frame_scores(audio_obj, text=hyp, align=True)
                    scored.append((nll, word_spans(pieces, attention) if pieces else []))
                    totals.append(float(nll.sum()))
                segs = extract_segments(scored)
                row = {
                    "id": uid,
                    "totals": totals,
                    "segments": [
                        {"start": s.start, "end": s.end, "reads": s.reads, "texts": s.texts}
                        for s in segs
                    ],
                }
                if llm_dir and "changed_spellings" in sources[-1][uid]:
                    row["changed_spellings"] = sources[-1][uid]["changed_spellings"]
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                done += 1
                if done % 100 == 0:
                    fh.flush()
            fh.flush()
        print(f"[segments] {dataset} shard {args.shard_index}/{args.num_shards}: wrote {done} rows (skipped {len(seen)})", flush=True)


def _select_base_system(seg_rows: dict[str, dict]) -> int:
    # Only original recognizers can receive the corpus-level base discount.
    return min(range(len(SYSTEMS)), key=lambda i: math.fsum(r["totals"][i] for r in seg_rows.values()))


def _read_seg_winner(seg: dict, base_idx: int, gamma: float = 0.05) -> int:
    reads = seg["reads"]
    scale = 1.0 - gamma
    return min(range(len(reads)), key=lambda i: (reads[i] * (scale if i == base_idx else 1.0), i != base_idx))


def _read_seg_text(row: dict, base_idx: int, gamma: float = 0.05) -> str:
    parts = []
    for seg in row["segments"]:
        w = seg["texts"][_read_seg_winner(seg, base_idx, gamma)]
        if w:
            parts.append(w)
    return " ".join(parts)


def run_lm(args):
    from model.probability.qwen import Qwen2BaseTextPrior

    llm_dir = getattr(args, "llm_dir", None)
    prior = Qwen2BaseTextPrior(model_name=args.qwen_dir, device=args.device)
    use_raw = args.raw_text

    for dataset in args.datasets:
        lang = _lang_for(dataset)
        lm_stage = stage_name(args.lm_stage, llm_dir, dataset)
        seg_rows = rows_at(args.run_dir, dataset, stage_name("segments", llm_dir, dataset))
        if not seg_rows:
            print(f"[lm] {dataset}: no segments found, skipping", flush=True)
            continue
        base_idx = _select_base_system(seg_rows)

        # Match Table 1 context construction exactly. Context is the concatenation
        # of earlier reference transcripts in the same chapter/conversation. The
        # no-context run keeps the same candidate scoring path with c = empty.
        groups: dict[str, list[tuple[tuple, str]]] = defaultdict(list)
        for uid in seg_rows:
            gk, sk = _group_and_sort_key(dataset, uid)
            groups[gk].append((sk, uid))
        ordered_uids = []
        for gk in sorted(groups):
            ordered_uids.extend(uid for _, uid in sorted(groups[gk], key=lambda x: x[0]))
        if args.no_context:
            context_by_uid = {uid: "" for uid in ordered_uids}
        else:
            manifest_contexts = build_contexts(dataset, args.data)
            context_by_uid = {uid: manifest_contexts.get(uid, "") for uid in ordered_uids}

        out_path, seen = _stage_writer(args.run_dir, dataset, lm_stage, args.shard_index, args.num_shards)
        done = 0
        scored_cands = 0
        with out_path.open("a", encoding="utf-8") as fh:
            for idx, uid in enumerate(ordered_uids):
                if idx % args.num_shards != args.shard_index:
                    continue
                if uid in seen:
                    continue
                row = seg_rows[uid]
                segs = row["segments"]
                draft_texts = [seg["texts"][_read_seg_winner(seg, base_idx)] for seg in segs]
                draft_norm = [t if use_raw else _normalize_for_lm(t, lang) for t in draft_texts]
                ctx = context_by_uid[uid]

                seg_scores: dict[str, dict] = {}
                for m, seg in enumerate(segs):
                    cand_norm = [t if use_raw else _normalize_for_lm(t, lang) for t in seg["texts"]]
                    uniq_norm = list(dict.fromkeys(cand_norm))
                    if len(uniq_norm) <= 1:
                        continue  # All systems agree on this segment after normalization

                    prefix_str = " ".join(t for t in draft_norm[:m] if t)
                    suffix_str = " ".join(t for t in draft_norm[m + 1:] if t)
                    prefix_tok_len = len(prior._ids(prefix_str)) if prefix_str else 0

                    by_norm: dict[str, dict] = {}
                    for cn in uniq_norm:
                        parts = [p for p in (prefix_str, cn, suffix_str) if p]
                        full_str = " ".join(parts)
                        if not full_str:
                            by_norm[cn] = {
                                "nll_full": 0.0, "len_full": 1,
                                "nll_from_seg": 0.0, "len_from_seg": 1,
                                "nll_seg": 0.0, "len_seg": 1,
                            }
                            continue
                        lp = prior.log_probs(full_str, context=ctx, include_eos=True)
                        # lp has length len(full_ids) + 1 (last entry is EOS)
                        nll_vec = (-lp).tolist()
                        total_toks = max(1, len(nll_vec) - 1)
                        nll_full = float(sum(nll_vec))

                        p_end = min(prefix_tok_len, total_toks)
                        seg_with_prefix = " ".join(p for p in (prefix_str, cn) if p)
                        seg_end = min(len(prior._ids(seg_with_prefix)) if seg_with_prefix else 0, total_toks)
                        if seg_end < p_end:
                            seg_end = p_end

                        nll_from_seg = float(sum(nll_vec[p_end:]))
                        len_from_seg = max(1, total_toks - p_end)
                        nll_seg = float(sum(nll_vec[p_end:seg_end]))
                        len_seg = max(1, seg_end - p_end)

                        by_norm[cn] = {
                            "nll_full": nll_full,
                            "len_full": total_toks,
                            "nll_from_seg": nll_from_seg,
                            "len_from_seg": len_from_seg,
                            "nll_seg": nll_seg,
                            "len_seg": len_seg,
                        }
                        scored_cands += 1

                    # Map back to the input system indices
                    seg_scores[str(m)] = {
                        "nll_full": [by_norm[cn]["nll_full"] for cn in cand_norm],
                        "len_full": [by_norm[cn]["len_full"] for cn in cand_norm],
                        "nll_from_seg": [by_norm[cn]["nll_from_seg"] for cn in cand_norm],
                        "len_from_seg": [by_norm[cn]["len_from_seg"] for cn in cand_norm],
                        "nll_seg": [by_norm[cn]["nll_seg"] for cn in cand_norm],
                    "len_seg": [by_norm[cn]["len_seg"] for cn in cand_norm],
                    "context": ctx,
                    }

                fh.write(json.dumps({
                    "id": uid,
                    "base": base_idx,
                    "context_mode": "none" if args.no_context else "table1_prior_transcripts",
                    "seg_scores": seg_scores,
                }, ensure_ascii=False) + "\n")
                done += 1
                if done % 100 == 0:
                    fh.flush()
            fh.flush()
        print(
            f"[lm/{lm_stage}] {dataset} shard {args.shard_index}/{args.num_shards}: wrote {done} utts ({scored_cands} seg cands)",
            flush=True,
        )


def _lm_metric(sc: dict, idx: int, scope: str, alpha: float) -> float:
    if scope == "full":
        return sc["nll_full"][idx] / (max(1, sc["len_full"][idx]) ** alpha)
    if scope == "seg":
        return sc["nll_seg"][idx] / (max(1, sc["len_seg"][idx]) ** alpha)
    return sc["nll_from_seg"][idx] / (max(1, sc["len_from_seg"][idx]) ** alpha)


def _decode_utterance(
    row: dict,
    lm_row: dict,
    *,
    base_idx: int,
    gamma: float,
    tau: float,
    alpha: float,
    scope: str,
    mode: str,
    lam: float,
    spelling_weight: float = 0.0,
) -> str:
    if spelling_weight and (mode != "gated-bayesian" or "changed_spellings" not in row):
        raise ValueError("Spelling credit requires Bayesian mode and new post-edit metadata")
    segs = row["segments"]
    seg_scores = lm_row["seg_scores"]
    parts = []
    for m, seg in enumerate(segs):
        reads = seg["reads"]
        r_base_adj = (1.0 - gamma) * reads[base_idx]
        if str(m) not in seg_scores:
            chosen = base_idx
        else:
            thr = r_base_adj * (1.0 + tau)
            admissible = [base_idx] + [i for i in range(len(reads)) if i != base_idx and reads[i] <= thr]
            if len(admissible) == 1:
                chosen = base_idx
            else:
                sc = seg_scores[str(m)]
                if mode == "gated-bayesian":
                    # True Bayesian log-posterior in matched nat units:
                    # -log P(y_seg | x_i) + lambda * (-log P(w_i, suffix | C, prefix) / L^alpha)
                    adjusted = adjusted_costs(
                        seg["texts"], reads, row.get("changed_spellings"), spelling_weight,
                    ) if spelling_weight else reads
                    chosen = min(
                        admissible,
                        key=lambda i: (
                            adjusted[i] + lam * _lm_metric(sc, i, scope, alpha),
                            i != base_idx,
                        ),
                    )
                else:
                    chosen = min(
                        admissible,
                        key=lambda i: (_lm_metric(sc, i, scope, alpha), i != base_idx),
                    )
        if seg["texts"][chosen]:
            parts.append(seg["texts"][chosen])
    return " ".join(parts)


def _eval_dataset_wer(
    refs: dict[str, str],
    seg_rows: dict[str, dict],
    lm_rows: dict[str, dict],
    *,
    lang: str,
    gamma: float,
    tau: float,
    alpha: float,
    scope: str,
    mode: str,
    lam: float,
    spelling_weight: float = 0.0,
) -> tuple[float, float, int]:
    base_idx = _select_base_system(seg_rows)
    read_pairs = []
    ref_pairs = []
    for uid, row in seg_rows.items():
        r_txt = refs[uid]
        read_pairs.append((r_txt, _read_seg_text(row, base_idx, gamma)))
        ref_pairs.append((
            r_txt,
            _decode_utterance(
                row, lm_rows[uid],
                base_idx=base_idx, gamma=gamma, tau=tau, alpha=alpha,
                scope=scope, mode=mode, lam=lam, spelling_weight=spelling_weight,
            ),
        ))
    return float(wer(read_pairs, language=lang)), float(wer(ref_pairs, language=lang)), base_idx


def run_evaluate(args):
    llm_dir = getattr(args, "llm_dir", None)
    export_hyp_dir = getattr(args, "export_hyp_dir", None)
    gamma = args.gamma
    scope = args.scope
    mode = args.mode
    spelling_weight = getattr(args, "spelling_weight", 0.0)

    # Always tune on the original four-way dev caches, including for a five-way test.
    dev_bundles = []
    for ds in DEV_DATASETS:
        seg_rows = rows_at(args.run_dir, ds, "segments")
        lm_rows = rows_at(args.run_dir, ds, args.lm_stage)
        if not seg_rows or not lm_rows:
            raise FileNotFoundError(f"Missing dev segments or {args.lm_stage} for {ds}")
        refs = _load_refs(args.run_dir, args.pred_dir, args.data, ds)
        base_idx = _select_base_system(seg_rows)
        dev_bundles.append((ds, refs, seg_rows, lm_rows, base_idx))

    # Pre-tokenize references and cache per-utterance edit distances for fast grid search
    total_dev_words = 0
    const_dev_err = 0
    active_dev: list[tuple[dict, dict, int, list[str], dict[str, int]]] = []
    for _ds, refs, seg_rows, lm_rows, base_idx in dev_bundles:
        for uid, row in seg_rows.items():
            rw = words(refs[uid], "en")
            total_dev_words += len(rw)
            lm_row = lm_rows[uid]
            # Utterances with no disputed segments have constant edits across all (tau, alpha, lam)
            if not lm_row["seg_scores"]:
                const_dev_err += edits(rw, words(_read_seg_text(row, base_idx, gamma), "en"))
            else:
                active_dev.append((row, lm_row, base_idx, rw, {}))

    taus = np.linspace(0.0, 0.20, 41).tolist()
    alphas = np.linspace(0.0, 1.2, 13).tolist()
    lams = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0] if mode == "gated-bayesian" else [1.0]

    best_err = None
    best_cfg = (0.0, 0.0, 1.0)
    for lam in lams:
        for alpha in alphas:
            for tau in taus:
                err = const_dev_err
                for row, lm_row, base_idx, rw, cache in active_dev:
                    hyp = _decode_utterance(
                        row, lm_row,
                        base_idx=base_idx, gamma=gamma, tau=tau, alpha=alpha,
                        scope=scope, mode=mode, lam=lam,
                    )
                    e = cache.get(hyp)
                    if e is None:
                        e = edits(rw, words(hyp, "en"))
                        cache[hyp] = e
                    err += e
                if best_err is None or err < best_err:
                    best_err = err
                    best_cfg = (tau, alpha, lam)

    best_tau, best_alpha, best_lam = best_cfg
    assert best_err is not None
    dev_ref_wer = 100.0 * best_err / total_dev_words
    dev_read_err = const_dev_err + sum(
        cache.setdefault(
            (rh := _read_seg_text(row, base_idx, gamma)),
            edits(rw, words(rh, "en")),
        )
        for row, _, base_idx, rw, cache in active_dev
    )
    dev_read_wer = 100.0 * dev_read_err / total_dev_words

    lines = [
        f"# REFLECT Table 2 Segment-Level Evaluation (`{args.lm_stage}`, `{mode}`, scope=`{scope}`, fixed $\\gamma={gamma:.2f}$)",
        "",
        f"- Merged dev ({', '.join(DEV_DATASETS)}): READ Seg. `{dev_read_wer:.2f}%` -> REFLECT Seg `{dev_ref_wer:.2f}%`",
        f"- Tuned on dev: $\\tau^*={best_tau:.4f}, \\alpha^*={best_alpha:.2f}$"
        + (f", $\\lambda^*={best_lam:.4f}$" if mode == "gated-bayesian" else ""),
        "",
        "| Dataset | READ Seg. | REFLECT Seg |",
        "|---|---:|---:|",
    ]
    eval_ds = tuple(args.datasets) if args.datasets else TABLE2_TEST_DATASETS
    for ds in eval_ds:
        seg_rows = rows_at(args.run_dir, ds, stage_name("segments", llm_dir, ds))
        lm_rows = rows_at(args.run_dir, ds, stage_name(args.lm_stage, llm_dir, ds))
        if not seg_rows or not lm_rows or len(lm_rows) < len(seg_rows):
            lines.append(f"| {ds} | — | — |")
            continue
        lang = _lang_for(ds)
        refs = _load_refs(args.run_dir, args.pred_dir, args.data, ds)
        read_w, ref_w, base_idx = _eval_dataset_wer(
            refs, seg_rows, lm_rows,
            lang=lang, gamma=gamma, tau=best_tau, alpha=best_alpha,
            scope=scope, mode=mode, lam=best_lam, spelling_weight=spelling_weight,
        )
        if export_hyp_dir:
            export_hypotheses(export_hyp_dir, ds, {
                uid: _decode_utterance(
                    row, lm_rows[uid], base_idx=base_idx, gamma=gamma, tau=best_tau,
                    alpha=best_alpha, scope=scope, mode=mode, lam=best_lam,
                )
                for uid, row in seg_rows.items()
            })
        lines.append(f"| {ds} | {read_w:.2f} | {ref_w:.2f} |")

    suffix = "_llm" if llm_dir else ""
    if spelling_weight:
        lines.insert(2, f"Post-edit spelling credit per matching substitution: {spelling_weight}.")
        suffix += f"_spelling_{spelling_weight}"
    if llm_dir:
        lines.insert(2, "Test streams include the LLM post-edit. Dev tuning uses four streams.\n")
    out_path = args.run_dir / f"report_table2_{args.lm_stage}_{mode}_{scope}{suffix}.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--pred-dir", type=Path, default=DEFAULT_PRED_DIR)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--dataset", action="append", dest="datasets", choices=ALL_DATASETS)
    parser.add_argument("--llm-dir", type=Path, help="Add the cached exp.postedit stream for test scoring")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)

    p_asr = sub.add_parser("asr")
    p_asr.add_argument("--system", required=True, choices=SYSTEMS)
    p_asr.add_argument("--whisper-dir", default=DEFAULT_WHISPER_DIR)
    p_asr.add_argument("--nemo-model", default=NEMO_CHECKPOINT)
    p_asr.add_argument("--omni-model", default=OMNI_CHECKPOINT)
    p_asr.add_argument("--batch-size", type=int, default=8)

    p_seg = sub.add_parser("segments")
    p_seg.add_argument("--cosyvoice-dir", default=DEFAULT_COSYVOICE_DIR)

    p_lm = sub.add_parser("lm")
    p_lm.add_argument("--qwen-dir", default=DEFAULT_QWEN_DIR)
    p_lm.add_argument("--lm-stage", default="lm_qwen2_05b")
    p_lm.add_argument("--no-context", action="store_true")
    p_lm.add_argument("--max-context-utts", type=int, default=0, help="0 = all preceding utterances in group")
    p_lm.add_argument("--raw-text", action="store_true", help="Do not style-normalize ASR text before LM")

    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--lm-stage", default="lm_qwen25_7b")
    p_ev.add_argument("--export-hyp-dir", type=Path, help="Export four-way id/hyp JSONL for exp.postedit")
    p_ev.add_argument(
        "--spelling-weight", type=float, default=0.0,
        help="Subtract this credit for each proposed spelling on every matching eligible path",
    )
    p_ev.add_argument("--gamma", type=float, default=0.05)
    p_ev.add_argument("--scope", choices=("from_seg", "full", "seg"), default="from_seg")
    p_ev.add_argument("--mode", choices=("gated", "gated-bayesian"), default="gated-bayesian")

    args = parser.parse_args()
    if args.command == "evaluate" and args.spelling_weight and (
        not math.isfinite(args.spelling_weight) or args.spelling_weight < 0
        or not args.llm_dir or args.mode != "gated-bayesian"
    ):
        parser.error("Use finite nonnegative --spelling-weight with --llm-dir and gated-bayesian")
    if args.llm_dir and (args.command == "asr" or getattr(args, "export_hyp_dir", None)):
        parser.error("--llm-dir is for rescoring only. Export hypotheses from the four-way run.")
    if args.command != "evaluate":
        args.datasets = args.datasets or list(DEV_DATASETS)
    if args.command == "asr":
        run_asr(args)
    elif args.command == "segments":
        run_segments(args)
    elif args.command == "lm":
        run_lm(args)
    elif args.command == "evaluate":
        run_evaluate(args)


if __name__ == "__main__":
    main()
