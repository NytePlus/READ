# Table 2 · Qwen2.5-Omni 模型规模与英语转录提示词（2026-12-09）
#
# 目的：排查 Omni 基线与论文 WER 的差距，分别比较模型规模和提示词的影响。
# 同一批语音、参考文本和贪心解码设置下，交叉比较 3B/7B 与当时 READ 的原提示
# 及 Qwen 官方提示。原提示指实验当时保存的 read 组，后续代码默认提示已变更。
#
# 配对抽样 WER（%），每个语料 12 条。
# | 数据集        | 参考词 | 3B 原提示 | 3B 官方 | 7B 原提示 | 7B 官方 |
# |---------------|-------:|----------:|--------:|----------:|--------:|
# | LS-other      |    197 |      5.08 |    4.57 |      2.03 |    1.52 |
# | TEDLIUM3-test |    285 |      3.16 |    4.21 |     11.93 |    2.81 |
#
# 全量配对 WER（%），每个配置共 6,714 条。
# | 数据集        | 语音数 | 3B 原提示 | 3B 官方 | 7B 原提示 | 7B 官方 |
# |---------------|-------:|----------:|--------:|----------:|--------:|
# | LS-clean      |   2620 |      1.71 |    2.14 |      1.59 |    1.74 |
# | LS-other      |   2939 |      3.90 |    4.52 |      3.49 |    3.45 |
# | TEDLIUM3-test |   1155 |      3.10 |    5.10 |      3.66 |    4.08 |
#
# TEDLIUM3-test 抽样中，7B 原提示有一句漏掉 22 个词。全量上该组优于 7B 官方提示。
# 7B 官方提示在 LS-other 全量上最低，其他两组语料的最低值出现在原提示下。
# 结果来源：exp/results/omni-size-prompt/summary.jsonl（抽样）
#           exp/results/omni-size-prompt-full/summary.jsonl（全量）

"""Cross Qwen2.5-Omni size with the current and upstream English ASR prompts."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data.corpora import CORPUS_SIZES, load_corpus
from eval.wer import edits
from utils import normalizer
from exp.reproduce import prediction_writer, rows_at
from model.backends.asr import QwenOmniASR

SIZES = ("3b", "7b")
PROMPTS = ("read", "official")
UPSTREAM = "https://github.com/QwenLM/Qwen2.5-Omni/blob/d8a31ca56c0456b6edfcbcbf4bdbb6ae2200ef42/cookbooks/universal_audio_understanding.ipynb"
OFFICIAL_SYSTEM = "You are a speech recognition model."
OFFICIAL_USER = "Transcribe the English audio into text without any punctuation marks."


def configure_templates(model):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": OFFICIAL_SYSTEM}]},
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": OFFICIAL_USER}]},
    ]
    official = model.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return {"read": model.template, "official": official}


def sample(args, dataset):
    with (args.data / f"{dataset}.jsonl").open() as stream:
        manifest = {r["id"]: r["text"] for r in map(json.loads, stream)}
    if len(manifest) != CORPUS_SIZES[dataset]:
        raise ValueError(f"Incomplete corpus manifest for {dataset}")
    if args.sample is None:
        return manifest
    ids = random.Random(args.seed).sample(sorted(manifest), min(args.sample, len(manifest)))
    return {uid: manifest[uid] for uid in ids}


def measure(args):
    if args.checkpoint is None:
        args.checkpoint = Path(f"weights/qwen-omni-{args.size}")
    if not (args.checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint not available at {args.checkpoint}")
    model = QwenOmniASR(
        str(args.checkpoint), device=args.device, gpu_memory_reserve_mib=args.gpu_memory_reserve_mib
    )
    templates = configure_templates(model)
    for dataset in args.dataset:
        selected = sample(args, dataset)
        with prediction_writer(args.output, dataset, args.size, args) as (seen, write):
            with (args.data / f"{dataset}.jsonl").open() as stream:
                excluded = {json.loads(line)["id"] for line in stream} - selected.keys()
            if seen - selected.keys():
                raise ValueError(f"Existing {dataset} output used a different sample")
            for uid, audio, rate, reference in load_corpus(
                dataset, args.data, shard_index=args.shard_index,
                num_shards=args.num_shards, exclude_ids=seen | excluded
            ):
                predictions = {}
                for prompt, template in templates.items():
                    model.template = template
                    predictions[prompt] = model.asr(audio, sample_rate=rate)[0]
                write({
                    "id": uid, "reference": reference, "predictions": predictions,
                    "checkpoint": str(args.checkpoint),
                })
                print(f"{dataset} {args.size} {uid}", flush=True)


def summarize(args):
    summaries = []
    for dataset in args.dataset:
        selected = sample(args, dataset)
        results = {size: rows_at(args.output, dataset, size) for size in SIZES}
        coverage = {size: len(rows.keys() & selected.keys()) for size, rows in results.items()}
        # Restrict comparisons to IDs present for all requested sizes if available.
        active = ("3b",) if args.three_b_only else SIZES
        if args.require_complete:
            for size in active:
                if results[size].keys() != selected.keys():
                    raise ValueError(
                        f"{dataset} {size} coverage is {coverage[size]}/{len(selected)} "
                        "with the requested manifest; cannot report a complete result"
                    )
        ids = selected.keys()
        for size in active:
            ids = ids & results[size].keys()
        summary = {"dataset": dataset, "coverage": coverage, "paired": len(ids), "target": len(selected)}
        if ids:
            references = {uid: normalizer.wer(selected[uid]) for uid in ids}
            total = sum(map(len, references.values()))
            summary["reference_words"] = total
            cells = {}
            for size in active:
                for prompt in PROMPTS:
                    for uid in ids:
                        if results[size][uid]["reference"] != selected[uid]:
                            raise ValueError(f"{dataset} reference mismatch for {uid}")
                    errors = sum(
                        edits(references[uid], normalizer.wer(results[size][uid]["predictions"][prompt]))
                        for uid in ids
                    )
                    cells[f"{size}/{prompt}"] = {"errors": errors, "wer": 100 * errors / total}
            summary["cells"] = cells
        summaries.append(json.dumps(summary, ensure_ascii=False))
    print(*summaries, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Prompt source: {UPSTREAM}")
    parser.add_argument("--dataset", action="append", choices=tuple(CORPUS_SIZES))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("exp/results/omni-size-prompt"))
    parser.add_argument("--sample", type=int, help="Randomly sample this many utterances per dataset")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    commands = parser.add_subparsers(dest="mode", required=True)
    run = commands.add_parser("run")
    run.add_argument("--size", choices=SIZES, required=True)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--device", default="auto")
    run.add_argument("--gpu-memory-reserve-mib", type=int, default=768)
    summary = commands.add_parser("report")
    summary.add_argument("--three-b-only", action="store_true")
    summary.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    if args.mode == "run" and args.gpu_memory_reserve_mib < 0:
        parser.error("--gpu-memory-reserve-mib must be nonnegative")
    args.dataset = args.dataset or ["LS-other", "TEDLIUM3-test"]
    (measure if args.mode == "run" else summarize)(args)


if __name__ == "__main__":
    main()
