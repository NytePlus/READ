# Table 1 · Whisper 候选排序中的结束标记（2026-12-08）
#
# 目的：检验长度分母是否计入 EOT，能否解释复现时的候选差异和 READ 重排差距。
# 同一组 beam 的累计对数概率均含 EOT。T 为不含 EOT 的文本 token 数。
# 仅改变分母，逐段排序、合并去重后取前 5 名。×0.95 仅调整首选的 READ NLL。
# LS-clean 配对抽样 96 条，1,919 个参考词，随机种子 20261208。表中为 WER（%）。
#
# | 分母        | Top-1 | Oracle | READ | READ ×0.95 |
# |-------------|------:|-------:|-----:|-----------:|
# | max(1, T)   |  3.39 |   1.25 | 3.18 |       2.76 |
# | T + 1       |  3.39 |   1.25 | 3.18 |       2.76 |
#
# 96 条的首选、候选集合和顺序均未改变。这批样本未显示分母能解释复现差距。
# 结果来源：exp/results/ls-clean-eot-paired/summary.json

"""Compare the two Whisper length denominators on a paired LS-clean sample."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from whisper.audio import N_SAMPLES

from data.corpora import load_corpus
from eval.scoring import READScore
from eval.wer import edits
from utils import normalizer
from exp.reproduce import rows_at
from model.backends.asr import WhisperASR, _unique_ranked
from model.cosyvoice_backend import CosyVoice2AudioGivenText


DATASET = "LS-clean"
VARIANTS = {"tokens": 0, "tokens_plus_eot": 1}


def read_rows(path):
    if not path.exists():
        return {}
    with path.open() as stream:
        return {row["id"]: row for row in map(json.loads, stream)}


def rank(chunks, denominator_offset):
    candidates = [(0.0, "")]
    for beams in chunks:
        combined = [
            (score + logprob / max(1, len(tokens) + denominator_offset), f"{prefix} {text}".strip())
            for score, prefix in candidates
            for logprob, tokens, text in beams
        ]
        candidates = _unique_ranked(combined, 60)
    return [text for _, text in candidates[:5]]


def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


@torch.inference_mode()
def decode(args, ids, excluded):
    path = args.output / "beams.jsonl"
    seen = read_rows(path)
    if set(seen) == ids:
        return
    model = WhisperASR("large-v3", device=args.whisper_device, beam_size=60,
                       download_root="weights/whisper")
    if args.whisper_device.startswith("cuda"):
        device = model.model.device
        encoder = model.model.encoder.cpu()

        def load_encoder(module, inputs):
            module.to(device)

        def release_encoder(module, inputs, output):
            module.cpu()

        encoder.register_forward_pre_hook(load_encoder)
        encoder.register_forward_hook(release_encoder, always_call=True)

    with path.open("a") as output:
        for uid, audio, rate, reference in load_corpus(
            DATASET, args.data, exclude_ids=excluded | seen.keys()
        ):
            assert rate == 16000
            chunks = [model._decoded_beams(chunk) for chunk in audio.split(N_SAMPLES)]
            append(output, {"id": uid, "reference": reference, "chunks": chunks,
                            "candidates": {name: rank(chunks, offset)
                                           for name, offset in VARIANTS.items()}})
            print(f"Decoded {uid}", flush=True)


def score(args, ids, excluded):
    beams = read_rows(args.output / "beams.jsonl")
    if set(beams) != ids:
        raise ValueError("Incomplete or mismatched beam artifact")
    path = args.output / "scores.jsonl"
    seen = read_rows(path)
    if set(seen) == ids:
        return
    base = rows_at(args.baseline, DATASET, "nbest")
    read = rows_at(args.baseline, DATASET, "table1")
    scorer = None
    with path.open("a") as output:
        for uid, audio, rate, _ in load_corpus(DATASET, args.data, exclude_ids=excluded | seen.keys()):
            cached = dict(zip(base[uid]["texts"], read[uid]["scores"], strict=True)) if uid in base and uid in read else {}
            values = {}
            recomputed = 0
            for texts in beams[uid]["candidates"].values():
                for text in texts:
                    if text in values:
                        continue
                    if text in cached:
                        values[text] = cached[text]
                    else:
                        if scorer is None:
                            scorer = READScore(CosyVoice2AudioGivenText(device=args.read_device))
                        values[text] = float(scorer.score(audio, text=text, sample_rate=rate))
                        recomputed += 1
            append(output, {"id": uid, "nll": values, "recomputed": recomputed})


def report(args, ids):
    beams = read_rows(args.output / "beams.jsonl")
    scores = read_rows(args.output / "scores.jsonl")
    if set(beams) != ids or set(scores) != ids:
        raise ValueError("The report requires every sampled utterance")
    baseline = rows_at(args.baseline, DATASET, "nbest")
    totals = {name: Counter() for name in VARIANTS}
    differences = Counter()
    reference_words = 0
    for uid, row in beams.items():
        ref = normalizer.wer(row["reference"])
        reference_words += len(ref)
        candidates = row["candidates"]
        old, new = candidates.values()
        differences["changed_top1"] += old[0] != new[0]
        differences["changed_ordered_list"] += old != new
        differences["changed_candidate_set"] += set(old) != set(new)
        differences["matches_original_ordered_list"] += uid in baseline and old == baseline[uid]["texts"]
        nll = scores[uid]["nll"]
        for name, texts in candidates.items():
            counter = totals[name]
            errors = [edits(ref, normalizer.wer(text)) for text in texts]
            selected = min(texts, key=nll.__getitem__)
            protected = min(texts, key=lambda text: nll[text] * (0.95 if text == texts[0] else 1))
            for metric, count in (("top1", errors[0]), ("oracle", min(errors)),
                                  ("read", errors[texts.index(selected)]),
                                  ("read_top1_x095", errors[texts.index(protected)])):
                counter[metric] += count
            counter["read_changes"] += selected != texts[0]
            counter["protected_changes"] += protected != texts[0]
    result = {
        "dataset": DATASET, "utterances": len(ids), "reference_words": reference_words,
        "seed": args.seed, "recomputed_nll": sum(row["recomputed"] for row in scores.values()),
        "differences": dict(differences),
        "variants": {
            name: {"counts": dict(counts), "wer": {
                metric: 100 * counts[metric] / reference_words
                for metric in ("top1", "oracle", "read", "read_top1_x095")
            }}
            for name, counts in totals.items()
        },
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    (args.output / "summary.json").write_text(rendered + "\n")
    print(rendered, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("exp/results/predictions"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--whisper-device", default="cuda:0")
    parser.add_argument("--read-device", default="cuda:1")
    args = parser.parse_args()
    manifest = args.data / f"{DATASET}.jsonl"
    with manifest.open() as stream:
        all_ids = [row["id"] for row in map(json.loads, stream)]
    ids = set(random.Random(args.seed).sample(all_ids, args.limit))
    args.output.mkdir(parents=True, exist_ok=True)
    sample = args.output / "sample.json"
    metadata = {"dataset": DATASET, "seed": args.seed, "ids": sorted(ids),
                "whisper_device": args.whisper_device, "read_device": args.read_device}
    if sample.exists() and json.loads(sample.read_text()) != metadata:
        parser.error("The output was initialized with a different sample or device")
    sample.write_text(json.dumps(metadata, indent=2) + "\n")
    excluded = set(all_ids) - ids
    decode(args, ids, excluded)
    score(args, ids, excluded)
    report(args, ids)


if __name__ == "__main__":
    main()
