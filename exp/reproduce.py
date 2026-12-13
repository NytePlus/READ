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

from data.corpora import CORPUS_SIZES, load_corpus
from eval.scoring import READScore
from eval.segments import combine_segments, word_spans
from eval.wer import edits, wer, words
from model.audio import Audio

SYSTEMS = ("large-v3", "medium", "nemo", "omni")
DATASETS = tuple(CORPUS_SIZES)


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


def asr_model(args):
    from model.backends.nemo import NeMoASR
    from model.backends.qwen_omni import QwenOmniASR
    from model.backends.whisper import WhisperASR

    if args.system == "nemo":
        return NeMoASR(args.nemo_model, device=args.device)
    if args.system == "omni":
        device = "auto" if args.device == "cuda" else args.device
        return QwenOmniASR(args.omni_model, device=device)
    return WhisperASR(
        "large-v3" if args.system == "nbest" else args.system,
        device=args.device,
        download_root=args.whisper_dir,
    )


@torch.inference_mode()
def generate(args):
    model = asr_model(args)
    for dataset in args.datasets:
        with prediction_writer(args.run_dir, dataset, args.system, args) as (seen, write):
            for utterance_id, audio, sample_rate, ref in corpus(dataset, args, seen):
                texts = model.asr(Audio(audio, sample_rate), n_best=5 if args.system == "nbest" else 1)
                if not texts:
                    raise RuntimeError(f"No transcription returned for {utterance_id}")
                write({"id": utterance_id, "reference": ref, "texts": texts})
        print(f"{dataset}: {args.system} complete for this shard")


def score(args):
    from model.probability.cosyvoice import CosyVoice2AudioGivenText

    model = CosyVoice2AudioGivenText(args.cosyvoice_dir, device=args.device)
    scorer = READScore(model)
    source_stages = ("nbest",) if args.stage == "table1" else SYSTEMS
    for dataset in args.datasets:
        source = [rows_at(args.run_dir, dataset, s) for s in source_stages]
        with prediction_writer(args.run_dir, dataset, args.stage, args) as (seen, write):
            for utterance_id, audio, sample_rate, ref in corpus(dataset, args, seen):
                if any(utterance_id not in stage for stage in source):
                    continue
                candidates = [stage[utterance_id]["texts"] for stage in source]
                if args.stage == "table1":
                    texts = candidates[0]
                    scores = [
                        float(scorer.score(Audio(audio, sample_rate), text=text))
                        for text in texts
                    ]
                    best = texts[min(range(len(texts)), key=scores.__getitem__)]
                    row = {"selected": best, "scores": scores}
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
    first_wer = wer((r["reference"], r["texts"][0]) for r in nbest.values())
    second_wer = wer((r["reference"], r["texts"][1]) for r in second)
    oracle = wer(
        (r["reference"], min(r["texts"], key=lambda t: edits(words(r["reference"]), words(t))))
        for r in nbest.values()
    )
    read = "—"
    if nbest.keys() == scored.keys():
        read = wer((r["reference"], scored[i]["selected"]) for i, r in nbest.items())
    return [first_wer, second_wer, read, oracle], (len(nbest), len(scored), len(second))


def table2_cells(run_dir, dataset, total=None):
    total = CORPUS_SIZES[dataset] if total is None else total
    systems = [rows_at(run_dir, dataset, system) for system in SYSTEMS]
    scored = rows_at(run_dir, dataset, "table2")
    results = [
        wer((r["reference"], r["texts"][0]) for r in system.values())
        if len(system) == total else "—"
        for system in systems
    ]
    if len(scored) == total and all(scored.keys() == system.keys() for system in systems):
        base = min(range(len(SYSTEMS)), key=lambda i: math.fsum(r["totals"][i] for r in scored.values()))
        results.append(wer((systems[0][i]["reference"], r["combined"][base]) for i, r in scored.items()))
    else:
        results.append("—")
    return results, (*map(len, systems), len(scored))


def report(args):
    lines = ["# READ 复现", "", "结果单位为语料级 WER（%）。— 表示该列待生成。", ""]
    if args.limit is not None:
        lines.extend([f"每个测试集只使用前 {args.limit} 条音频，结果用于验证流程。", ""])
    for title, labels, summary in [
        ("Table 1", ["1st", "2nd", "Rescoring w/ READ", "Oracle"], table1_cells),
        ("Table 2", ["Whisper large-v3", "Whisper medium", "NeMo", "Qwen2.5-Omni", "Seg."], table2_cells),
    ]:
        lines.extend([
            f"## {title}", "",
            "| Dataset | " + " | ".join(labels) + " |",
            "|---|" + "---:|" * len(labels),
        ])
        notes = []
        for dataset in args.datasets:
            total = min(CORPUS_SIZES[dataset], args.limit or CORPUS_SIZES[dataset])
            cells, counts = summary(args.run_dir, dataset, total)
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
    parser.add_argument("--run-dir", type=Path, default=Path("exp/results/predictions"))
    parser.add_argument("--dataset", action="append", dest="datasets", choices=DATASETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    commands = parser.add_subparsers(dest="command", required=True)
    asr = commands.add_parser("asr")
    asr.add_argument("system", choices=("nbest", *SYSTEMS))
    asr.add_argument("--whisper-dir", default="weights/whisper")
    asr.add_argument("--nemo-model", default="weights/nemo/parakeet-tdt-0.6b-v2.nemo")
    asr.add_argument("--omni-model", default="weights/qwen-omni-3b")
    read = commands.add_parser("read")
    read.add_argument("stage", choices=("table1", "table2"))
    read.add_argument("--cosyvoice-dir", default="weights/CosyVoice2-0.5B")
    output = commands.add_parser("report")
    output.add_argument("--output", type=Path, default=Path("exp/results/READ.md"))
    args = parser.parse_args()
    args.datasets = args.datasets or DATASETS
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
