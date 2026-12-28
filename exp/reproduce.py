"""Generate resumable READ predictions and the two reduced paper tables."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from data.corpora import CORPUS_SIZES, DATASET_LANGUAGES, load_corpus
from eval.postedit import export_hypotheses, load_candidates, stage_name
from eval.scoring import READScore
from eval.segments import combine_segments, word_spans
from eval.table1 import TOP1_WEIGHT, normalize_candidate, select_candidate
from eval.wer import edits, wer, words
from model.audio import Audio

SYSTEMS = ("large-v3", "medium", "nemo", "omni")
DATASETS = tuple(CORPUS_SIZES)
RUN_DIR = Path("exp/results/predictions-selected")
REPORT_PATH = Path("exp/results/READ-selected.md")
NEMO_CHECKPOINT = "weights/nemo/stt_en_fastconformer_transducer_large.nemo"
OMNI_CHECKPOINT = "weights/qwen-omni-7b"


def rows_at(run_dir: Path, dataset: str, stage: str) -> dict:
    rows = {}
    for file in sorted((run_dir / dataset).glob(f"{stage}.*.jsonl")):
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError(f"Duplicate {dataset} ID {row['id']} in {stage}")
                rows[row["id"]] = row
    return rows


@contextmanager
def prediction_writer(run_dir: Path, dataset: str, stage: str, args):
    path = run_dir / dataset / f"{stage}.{args.shard_index}-of-{args.num_shards}.jsonl"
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

        def write(row):
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
            stream.flush()

        yield seen, write


def corpus(dataset, args, seen):
    return load_corpus(
        dataset, args.data, shard_index=args.shard_index, num_shards=args.num_shards,
        limit=args.limit, exclude_ids=seen,
    )


def batches(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def asr_model(args, language: str = "en"):
    from model.backends.nemo import NeMoASR
    from model.backends.qwen_omni import (
        OMNI_ASR_SYSTEM_PROMPT,
        OMNI_CHINESE_ASR_PROMPT,
        OMNI_ENGLISH_ASR_PROMPT,
        QwenOmniASR,
    )
    from model.backends.whisper import WhisperASR

    if args.system == "nemo":
        return NeMoASR(args.nemo_model, device=args.device)
    if args.system == "omni":
        device = "auto" if args.device == "cuda" else args.device
        prompt = OMNI_ENGLISH_ASR_PROMPT if language == "en" else OMNI_CHINESE_ASR_PROMPT
        return QwenOmniASR(
            args.omni_model, device=device,
            system_prompt=OMNI_ASR_SYSTEM_PROMPT, prompt=prompt,
        )
    whisper_lang = "zh" if language == "zh-en" else language
    whisper_prompt = "以下是普通话的句子。" if language in ("zh", "zh-en") else None
    return WhisperASR(
        "large-v3" if args.system == "nbest" else args.system,
        device=args.device,
        language=whisper_lang,
        initial_prompt=whisper_prompt,
        download_root=args.whisper_dir,
    )


@torch.inference_mode()
def generate(args):
    model = None
    loaded_lang = None
    for dataset in args.datasets:
        lang = DATASET_LANGUAGES.get(dataset, "en")
        if model is None:
            model = asr_model(args, lang)
            loaded_lang = lang
        elif lang != loaded_lang:
            if hasattr(model, "language"):
                model.language = "zh" if lang == "zh-en" else lang
            if hasattr(model, "initial_prompt"):
                model.initial_prompt = "以下是普通话的句子。" if lang in ("zh", "zh-en") else None
            if hasattr(model, "set_prompt"):
                from model.backends.qwen_omni import OMNI_CHINESE_ASR_PROMPT, OMNI_ENGLISH_ASR_PROMPT
                model.set_prompt(OMNI_ENGLISH_ASR_PROMPT if lang == "en" else OMNI_CHINESE_ASR_PROMPT)
            loaded_lang = lang
        n_best = 5 if args.system == "nbest" else 1
        batch_size = max(1, getattr(args, "batch_size", 1))
        with prediction_writer(args.run_dir, dataset, args.system, args) as (seen, write):
            for batch in batches(corpus(dataset, args, seen), batch_size):
                outputs = model.asr_batch(
                    [Audio(audio, sample_rate) for _, audio, sample_rate, _ in batch],
                    n_best=n_best,
                )
                for (utterance_id, _, _, ref), texts in zip(batch, outputs, strict=True):
                    if not texts:
                        raise RuntimeError(f"Empty transcription for {dataset}/{utterance_id}")
                    write({"id": utterance_id, "reference": ref, "texts": texts})
        print(f"{dataset}: {args.system} complete for this shard")


def score(args):
    from model.probability.cosyvoice import CosyVoice2AudioGivenText

    model = CosyVoice2AudioGivenText(args.cosyvoice_dir, device=args.device)
    scorer = READScore(model)
    llm_dir = getattr(args, "llm_dir", None)
    source_stages = ("nbest",) if args.stage == "table1" else SYSTEMS
    for dataset in args.datasets:
        source = [rows_at(args.run_dir, dataset, s) for s in source_stages]
        if llm_dir:
            source.append(load_candidates(llm_dir, dataset, source))
        stage = stage_name(args.stage, llm_dir, dataset)
        with prediction_writer(args.run_dir, dataset, stage, args) as (seen, write):
            for utterance_id, audio, sample_rate, _ref in corpus(dataset, args, seen):
                if any(utterance_id not in stage for stage in source):
                    continue
                candidates = [stage[utterance_id]["texts"] for stage in source]
                if args.stage == "table1":
                    texts = candidates[0]
                    lang = DATASET_LANGUAGES.get(dataset, "en")
                    scoring_texts = [normalize_candidate(text, lang) for text in texts]
                    scores_by_text = {
                        text: float(scorer.score(Audio(audio, sample_rate), text=text))
                        for text in dict.fromkeys(scoring_texts)
                    }
                    scores = [scores_by_text[text] for text in scoring_texts]
                    winner = select_candidate(scores)
                    row = {
                        "selected": texts[winner], "selected_index": winner, "scores": scores,
                        "scoring_texts": scoring_texts, "top1_weight": TOP1_WEIGHT,
                    }
                else:
                    scored = []
                    totals = []
                    for texts in candidates:
                        nll, attention, pieces = scorer.frame_scores(
                            Audio(audio, sample_rate), text=texts[0], align=True
                        )
                        scored.append((nll, word_spans(pieces, attention) if pieces else []))
                        totals.append(float(nll.sum()))
                    row = {
                        "totals": totals,
                        # The fifth stream competes in every segment. Only the original
                        # recognizers can be chosen as the discounted corpus base.
                        "combined": [combine_segments(scored, i) for i in range(len(SYSTEMS))],
                    }
                write({"id": utterance_id, **row})
        print(f"{dataset}: {args.stage} saved for available input in this shard")


def table1_cells(run_dir, dataset, total=None):
    nbest = rows_at(run_dir, dataset, "nbest")
    scored = rows_at(run_dir, dataset, "table1")
    total = CORPUS_SIZES[dataset] if total is None else total
    second = [item for item in nbest.values() if len(item["texts"]) >= 2]
    if len(nbest) != total:
        return ["—"] * 4, (len(nbest), len(scored), len(second))
    lang = DATASET_LANGUAGES.get(dataset, "en")
    first_wer = wer(((r["reference"], r["texts"][0]) for r in nbest.values()), language=lang)
    second_wer = wer(((r["reference"], r["texts"][1]) for r in second), language=lang)
    oracle = wer(
        ((r["reference"], min(r["texts"], key=lambda t: edits(words(r["reference"], lang), words(t, lang))))
         for r in nbest.values()),
        language=lang,
    )
    read = "—"
    if nbest.keys() == scored.keys():
        read = wer(((r["reference"], scored[i]["selected"]) for i, r in nbest.items()), language=lang)
    return [first_wer, second_wer, read, oracle], (len(nbest), len(scored), len(second))


def table2_cells(run_dir, dataset, total=None, *, llm_dir=None, export_hyp_dir=None):
    total = CORPUS_SIZES[dataset] if total is None else total
    systems = [rows_at(run_dir, dataset, system) for system in SYSTEMS]
    scored = rows_at(run_dir, dataset, stage_name("table2", llm_dir, dataset))
    lang = DATASET_LANGUAGES.get(dataset, "en")
    results = [
        wer(((r["reference"], r["texts"][0]) for r in system.values()), language=lang)
        if len(system) == total else "—"
        for system in systems
    ]
    if llm_dir:
        extra = load_candidates(llm_dir, dataset, systems)
        results.append(wer(
            ((systems[0][uid]["reference"], row["texts"][0]) for uid, row in extra.items()),
            language=lang,
        ) if len(extra) == total else "—")
        systems.append(extra)
    if len(scored) == total and all(scored.keys() == system.keys() for system in systems):
        base = min(range(len(SYSTEMS)), key=lambda i: math.fsum(r["totals"][i] for r in scored.values()))
        hyps = {uid: r["combined"][base] for uid, r in scored.items()}
        if export_hyp_dir:
            export_hypotheses(export_hyp_dir, dataset, hyps)
        results.append(wer(((systems[0][uid]["reference"], hyp) for uid, hyp in hyps.items()), language=lang))
    else:
        results.append("—")
    return results, (*map(len, systems), len(scored))


def report(args):
    llm_dir = getattr(args, "llm_dir", None)
    lines = ["# READ 复现", "", "结果单位为语料级 WER（%）。— 表示该列待生成。", ""]
    if args.limit is not None:
        lines.extend([f"每个测试集只使用前 {args.limit} 条音频，结果用于验证流程。", ""])
    for title, labels, summary in [
        ("Table 1", ["1st", "2nd", "Rescoring w/ READ", "Oracle"], table1_cells),
        ("Table 2", ["Whisper large-v3", "Whisper medium", "NeMo", "Qwen2.5-Omni",
                     *(["LLM", "Seg. (5)"] if llm_dir else ["Seg."])], table2_cells),
    ]:
        lines.extend([
            f"## {title}", "",
            "| Dataset | " + " | ".join(labels) + " |",
            "|---|" + "---:|" * len(labels),
        ])
        notes = []
        for dataset in args.datasets:
            total = min(CORPUS_SIZES[dataset], args.limit or CORPUS_SIZES[dataset])
            kwargs = {} if summary is table1_cells else {
                "llm_dir": llm_dir, "export_hyp_dir": getattr(args, "export_hyp_dir", None),
            }
            cells, counts = summary(args.run_dir, dataset, total, **kwargs)
            lines.append("| " + " | ".join([dataset, *cells]) + " |")
            notes.append(f"- {dataset}（{total} 条） · " + " / ".join(map(str, counts)))
        descriptions = {
            "Table 1": "按顺序记录 N-best、READ 重排和有第二候选的条数。第二候选 WER 以有对应候选的音频为分母。",
            "Table 2": "按表头顺序记录各列已处理的音频条数。",
        }
        lines.extend(["", descriptions[title], "", *notes, ""])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.output.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write("\n".join(lines))
            stream.flush()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--dataset", action="append", dest="datasets", choices=DATASETS)
    parser.add_argument("--llm-dir", type=Path, help="Add the cached exp.postedit stream to Table 2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    commands = parser.add_subparsers(dest="command", required=True)
    asr = commands.add_parser("asr")
    asr.add_argument("system", choices=("nbest", *SYSTEMS))
    asr.add_argument("--whisper-dir", default="weights/whisper")
    asr.add_argument("--nemo-model", default=NEMO_CHECKPOINT)
    asr.add_argument("--omni-model", default=OMNI_CHECKPOINT)
    asr.add_argument("--batch-size", type=int, default=1)
    read = commands.add_parser("read")
    read.add_argument("stage", choices=("table1", "table2"))
    read.add_argument("--cosyvoice-dir", default="weights/CosyVoice2-0.5B")
    output = commands.add_parser("report")
    output.add_argument("--export-hyp-dir", type=Path, help="Export four-way id/hyp files for exp.postedit")
    output.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.datasets = args.datasets or DATASETS
    if args.llm_dir and (args.command == "asr" or getattr(args, "stage", None) == "table1"
                         or getattr(args, "export_hyp_dir", None)):
        parser.error("--llm-dir is for Table 2 rescoring. Export hypotheses from the four-way run.")
    if args.command == "report" and args.output is None:
        args.output = REPORT_PATH.with_name(REPORT_PATH.stem + "-llm.md") if args.llm_dir else REPORT_PATH
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    if args.command == "report" and args.limit is not None and args.num_shards != 1:
        parser.error("Sample reports require a single shard")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    handlers = {"asr": generate, "read": score, "report": report}
    handlers[args.command](args)


if __name__ == "__main__":
    main()
