# Table 1 · 在另两个语料上复核 LS-clean 的重排结果（2026-12-08 至 09）
#
# 目的：检验改变 CosyVoice2 评分输入或给首选加权，能否在其他语料上改善 WER。
# 各语料固定同一批 N-best，分别用原文和 HyPoradise 规范化文本（HP）评分。
# ×0.95 表示仅将首选的 NLL 乘以 0.95 再取最小值。按原候选评测，全量 WER（%）。
#
# | 数据集        | 语音数 | Top-1 | Oracle | 原文 | HP   | 原文×0.95 | HP×0.95 |
# |---------------|-------:|------:|-------:|-----:|-----:|----------:|--------:|
# | LS-other      |   2939 |  3.72 |   2.21 | 4.82 | 4.78 |      3.70 |    3.69 |
# | TEDLIUM3-test |   1155 |  3.85 |   2.66 | 4.00 | 3.92 |      3.81 |    3.83 |
#
# 两组直接重排时 HP 均略优于原文，但 WER 仍高于 Top-1。首选加权后 HP 的影响方向不一致。
# 结果来源：exp/results/table1-hyporadise-input/<数据集>/summary.json

"""Run the LS-clean paired READ experiment on the other Table 1 corpora."""
import argparse
import math
import time
from types import SimpleNamespace
from pathlib import Path

from data.corpora import CORPUS_SIZES, load_corpus
from exp.tmp.audit_hyporadise_input import normalize, read_rows, report, select, shard_path
from exp.reproduce import prediction_writer, rows_at
from eval.scoring import READScore
from model.cosyvoice_backend import CosyVoice2AudioGivenText

DATA = Path("data")
BASE = Path("exp/results/predictions")
OUTPUT = Path("exp/results/table1-hyporadise-input")


def score_available(dataset, args, scorer):
    manifest = read_rows(DATA / f"{dataset}.jsonl")
    if len(manifest) != CORPUS_SIZES[dataset]:
        raise ValueError(f"{dataset}: incomplete corpus manifest")
    expected = set(list(manifest)[args.shard_index::args.num_shards])
    candidates = rows_at(BASE, dataset, "nbest")
    if not candidates.keys() <= manifest.keys():
        raise ValueError(f"{dataset}: unexpected candidate IDs")
    available = candidates.keys() & expected
    with prediction_writer(OUTPUT, dataset, "scores", args) as (seen, write):
        if not seen <= available:
            raise ValueError(f"{dataset}: scored candidates are missing")
        for uid, audio, rate, reference in load_corpus(
            dataset, DATA, shard_index=args.shard_index, num_shards=args.num_shards,
            exclude_ids=(expected - available) | seen,
        ):
            row = candidates[uid]
            texts = row["texts"]
            if reference != row["reference"] or not texts:
                raise ValueError(f"{uid}: invalid candidate list")
            transformed = [normalize(text) for text in texts]
            scores = {
                text: float(scorer.score(audio, text=text, sample_rate=rate))
                for text in dict.fromkeys(texts + transformed)
            }
            if not all(map(math.isfinite, scores.values())):
                raise ValueError(f"{uid}: invalid READ score")
            raw = [scores[text] for text in texts]
            hp = [scores[text] for text in transformed]
            write({
                "id": uid, "original_texts": texts, "texts": transformed,
                "raw_scores": raw, "scores": hp,
                "computed": len(set(transformed) - set(texts)),
                "selected_index": select(hp),
                "selected_index_top1_x095": select(hp, 0.95),
            })
            seen.add(uid)
    print(f"{dataset} shard {args.shard_index}: scored {len(seen)}/{len(expected)}", flush=True)
    return seen == expected


def summarize(dataset, args):
    output = OUTPUT / dataset
    manifest = read_rows(DATA / f"{dataset}.jsonl")
    candidates = rows_at(BASE, dataset, "nbest")
    if candidates.keys() != manifest.keys():
        raise ValueError(f"{dataset}: incomplete candidate lists")
    raw = {}
    for i in range(args.shards):
        for uid, row in read_rows(shard_path(i, args.shards, output)).items():
            if row["original_texts"] != candidates[uid]["texts"]:
                raise ValueError(f"{uid}: candidate texts changed after scoring")
            raw[uid] = {"scores": row["raw_scores"]}
    report(args, candidates, raw, list(manifest), output)

    standard_output = SimpleNamespace(shard_index=0, num_shards=1)
    saved = rows_at(BASE, dataset, "table1")
    with prediction_writer(BASE, dataset, "table1", standard_output) as (_, write):
        for uid, row in candidates.items():
            scores = raw[uid]["scores"]
            result = {"id": uid, "selected": row["texts"][select(scores)], "scores": scores}
            if uid in saved:
                if saved[uid] != result:
                    raise ValueError(f"{uid}: paired and saved raw scores differ")
                continue
            write(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("LS-other", "TEDLIUM3-test"))
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.shards < 1 or args.shard is not None and not 0 <= args.shard < args.shards:
        parser.error("Invalid shard configuration")
    if args.shard is None:
        summarize(args.dataset, args)
        return
    args.shard_index, args.num_shards = args.shard, args.shards
    scorer = READScore(CosyVoice2AudioGivenText(device="cuda:0"))
    while not score_available(args.dataset, args, scorer) and not args.once:
        time.sleep(120)


if __name__ == "__main__":
    main()
