# Table 1 · 候选文本格式对 READ 整句重排的影响（2026-12-08）
#
# 目的：检验直接取最小 NLL 时 WER 上升，是否源于送给 CosyVoice2 的文本格式。
# 固定 LS-clean 全量 2,620 条语音的 N-best 列表，仅改变评分输入。HP 指
# HyPoradise 英文规范化及数字转写。按选中下标取原候选计算 WER，参考词共 53,027 个。
# 首选权重仅乘在第一条候选的 NLL 上，再取最小值。改选数以原 Top-1 为基准。
#
# | 评分输入 | 首选权重 | 改选数 | 词错误数 | WER (%) |
# |----------|---------:|-------:|---------:|--------:|
# | 原文     |     1.00 |   1034 |     1528 |    2.88 |
# | HP       |     1.00 |    784 |     1543 |    2.91 |
# | 原文     |     0.95 |     16 |     1106 |    2.09 |
# | HP       |     0.95 |     13 |     1095 |    2.06 |
#
# Top-1 WER 为 2.26%。单独规范化未改善直接重排，首选加权后两种输入均优于 Top-1。
# 结果来源：exp/results/ls-clean-hyporadise-input/summary.json

"""Score the fixed LS-clean N-best lists with HyPoradise candidate text.

Use the HyPoradise normalizers from Hypo2Trans commit
27824d9da316b34855157dd9f6b80ea47119e804 as hp_normalizers and num2words
0.5.14 on PYTHONPATH. Run one process per --shard and then omit --shard
to aggregate with the same --shards value.
"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import torch

from data.corpora import CORPUS_SIZES, load_corpus
from eval.scoring import READScore
from eval.wer import edits
from utils import normalizer
from hp_normalizers.english import EnglishTextNormalizer
from model.cosyvoice_backend import CosyVoice2AudioGivenText
from num2words import num2words


DATASET = "LS-clean"
OUTPUT = Path("exp/results/ls-clean-hyporadise-input")
BASE = Path("exp/results/predictions") / DATASET
NUMBER = re.compile(r"[-+]?\d*\.?\d+|\d+%?")
NORMALIZER = EnglishTextNormalizer()


def normalize(text):
    normalized = NORMALIZER(text)
    try:
        normalized = NUMBER.sub(lambda match: num2words(match.group()), normalized).replace("%", " percent")
    except Exception:
        pass
    return normalized if normalized else "<UNK>"


def read_rows(path):
    rows = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            uid = row["id"]
            if uid in rows:
                raise ValueError(f"{path}: duplicate {uid}")
            rows[uid] = row
    return rows


def select(scores, top1_weight=1.0):
    return min(range(len(scores)), key=lambda i: scores[i] * (top1_weight if i == 0 else 1.0))


def load_inputs():
    candidates = read_rows(BASE / "nbest.0-of-1.jsonl")
    raw = read_rows(BASE / "table1.0-of-1.jsonl")
    manifest = read_rows(Path("data") / f"{DATASET}.jsonl")
    if candidates.keys() != raw.keys() or candidates.keys() != manifest.keys():
        raise ValueError("Baseline artifacts and manifest have different utterances")
    if len(candidates) != CORPUS_SIZES[DATASET]:
        raise ValueError("Incomplete baseline artifacts")
    for uid, row in candidates.items():
        texts, scores = row["texts"], raw[uid]["scores"]
        if not texts or len(texts) != len(scores) or not all(map(math.isfinite, scores)):
            raise ValueError(f"{uid}: invalid baseline scores")
        scores_by_text = dict(zip(texts, scores, strict=True))
        if any(score != scores_by_text[text] for text, score in zip(texts, scores, strict=True)):
            raise ValueError(f"{uid}: identical candidate text has different baseline scores")
        if row["reference"] != manifest[uid]["text"] or raw[uid]["selected"] != texts[select(scores)]:
            raise ValueError(f"{uid}: baseline reference or selection mismatch")
    return candidates, raw, list(manifest)


def shard_path(index, count, output=OUTPUT):
    return output / f"scores.{index}-of-{count}.jsonl"


@torch.inference_mode()
def score(args, candidates, raw, manifest):
    path = shard_path(args.shard, args.shards)
    ids = set(manifest[args.shard::args.shards])
    seen = read_rows(path).keys() if path.exists() else set()
    if not seen <= ids:
        raise ValueError(f"{path}: contains IDs from outside this shard")
    if seen == ids:
        return

    scorer = READScore(CosyVoice2AudioGivenText(device="cuda:0"))
    with path.open("a") as stream:
        for count, (uid, audio, rate, _) in enumerate(load_corpus(
            DATASET, "data", shard_index=args.shard, num_shards=args.shards, exclude_ids=seen
        ), 1):
            original = candidates[uid]["texts"]
            transformed = [normalize(text) for text in original]
            cache = dict(zip(original, raw[uid]["scores"], strict=True))
            computed = 0
            scores = []
            for text in transformed:
                if text not in cache:
                    cache[text] = float(scorer.score(audio, text=text, sample_rate=rate))
                    computed += 1
                scores.append(cache[text])
            row = {
                "id": uid, "texts": transformed, "scores": scores, "computed": computed,
                "selected_index": select(scores), "selected_index_top1_x095": select(scores, 0.95),
            }
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
            if count % 100 == 0:
                print(f"Scored {len(seen) + count}/{len(ids)}", flush=True)
    if read_rows(path).keys() != ids:
        raise ValueError(f"{path}: scoring did not cover the whole shard")


def report(args, candidates, raw, manifest, output=OUTPUT):
    normalized = {}
    for i in range(args.shards):
        path = shard_path(i, args.shards, output)
        shard = read_rows(path)
        if shard.keys() != set(manifest[i::args.shards]):
            raise ValueError(f"{path}: coverage mismatch")
        normalized.update(shard)

    counts = Counter()
    totals = {name: Counter() for name in ("raw", "raw_x095", "hp", "hp_x095")}
    paired = {name: Counter() for name in ("hp", "hp_x095")}
    for uid, row in candidates.items():
        texts = row["texts"]
        ref = normalizer.wer(row["reference"])
        errors = [edits(ref, normalizer.wer(text)) for text in texts]
        changed = [new != old for new, old in zip(normalized[uid]["texts"], texts, strict=True)]
        counts.update({
            "reference_words": len(ref), "top1_errors": errors[0], "oracle_errors": min(errors),
            "candidates": len(texts), "changed_inputs": sum(changed), "utterances_with_changes": any(changed),
            "utterances_with_normalized_ties": len(set(normalized[uid]["texts"])) < len(set(texts)),
            "computed_scores": normalized[uid]["computed"],
        })
        raw_scores, hp_scores = raw[uid]["scores"], normalized[uid]["scores"]
        if normalized[uid]["texts"] != [normalize(text) for text in texts]:
            raise ValueError(f"{uid}: normalized texts and candidates are misaligned")
        if len(hp_scores) != len(texts) or not all(map(math.isfinite, hp_scores)):
            raise ValueError(f"{uid}: normalized scores and candidates are misaligned")
        for weight, suffix in ((1.0, ""), (0.95, "_x095")):
            raw_index, hp_index = select(raw_scores, weight), select(hp_scores, weight)
            for name, index in (("raw" + suffix, raw_index), ("hp" + suffix, hp_index)):
                error = errors[index]
                totals[name].update({
                    "errors": error, "swaps": index != 0,
                    "better": error < errors[0], "worse": error > errors[0],
                    "same_errors_swaps": index != 0 and error == errors[0],
                    "correct_top1_made_wrong": errors[0] == 0 and error > 0,
                })
            paired["hp" + suffix].update({
                "different_index": hp_index != raw_index,
                "better": errors[hp_index] < errors[raw_index],
                "different_index_same_normalized_text": hp_index != raw_index
                and normalized[uid]["texts"][hp_index] == normalized[uid]["texts"][raw_index],
                "worse": errors[hp_index] > errors[raw_index],
            })

    for counter in totals.values():
        counter["wer"] = 100 * counter["errors"] / counts["reference_words"]
    summary = {"utterances": len(candidates), **counts, "variants": totals, "paired_vs_raw": paired}
    rendered = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(rendered + "\n")
    print(rendered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int, default=2)
    args = parser.parse_args()
    if args.shards < 1 or args.shard is not None and not 0 <= args.shard < args.shards:
        parser.error("Invalid shard configuration")
    inputs = load_inputs()
    if args.shard is None:
        report(args, *inputs)
    else:
        score(args, *inputs)


if __name__ == "__main__":
    main()
