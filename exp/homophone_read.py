"""Five LibriSpeech homophone cases scored on one local READ interval."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import cmudict
import soundfile as sf
import torch
from wordfreq import zipf_frequency

from eval.homophones import local_frame_span, local_read, read_cv
from eval.scoring import READScore
from model.audio import Audio


SOURCE_IDS = {
    "AIR": "260-123288-0004",
    "ROAD": "1995-1837-0025",
    "WHOLE": "1089-134691-0007",
    "SOUL": "1089-134686-0007",
    "RAIN": "237-134500-0006",
}
SOURCE_WORDS = tuple(SOURCE_IDS)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def pronunciation_index():
    dictionary = cmudict.dict()
    groups = defaultdict(set)
    for word, pronunciations in dictionary.items():
        if word.isalpha() and len(word) > 1:
            for pronunciation in pronunciations:
                groups[tuple(pronunciation)].add(word)
    return dictionary, groups


def prepare(root: Path) -> list[dict]:
    """Choose five test-clean utterances and five exact CMU homophones each."""
    dictionary, groups = pronunciation_index()
    cases = {}
    for transcript in sorted((root / "test-clean").rglob("*.trans.txt")):
        for line in transcript.read_text().splitlines():
            utterance, text = line.split(maxsplit=1)
            for source in SOURCE_WORDS:
                if source in cases or utterance != SOURCE_IDS[source]:
                    continue
                match = re.search(rf"\b{source}\b", text)
                if match is None:
                    continue
                pronunciations = dictionary[source.lower()]
                words = set()
                for pronunciation in pronunciations:
                    words.update(groups[tuple(pronunciation)])
                words.discard(source.lower())
                candidates = sorted(
                    words,
                    key=lambda word: (-zipf_frequency(word, "en"), word),
                )[:5]
                if len(candidates) < 5:
                    continue
                replacements = [
                    {
                        "word": word.upper(),
                        "text": text[: match.start()] + word.upper() + text[match.end() :],
                        "zipf_frequency": float(zipf_frequency(word, "en")),
                    }
                    for word in candidates
                ]
                cases[source] = {
                    "id": utterance,
                    "speaker": utterance.split("-", 1)[0],
                    "audio": str(transcript.with_name(f"{utterance}.flac")),
                    "gt": text,
                    "source_word": source,
                    "start": match.start(),
                    "end": match.end(),
                    "pronunciations": pronunciations,
                    "candidates": replacements,
                }
    missing = [word for word in SOURCE_WORDS if word not in cases]
    if missing:
        raise ValueError(f"No five-candidate LibriSpeech cases for: {missing}")
    return [cases[word] for word in SOURCE_WORDS]


def score_case(model, case: dict) -> dict:
    waveform, rate = sf.read(case["audio"], dtype="float32")
    observed = Audio(torch.from_numpy(waveform), rate)
    scorer = READScore(model)
    nll, attention, pieces = scorer.frame_scores(observed, text=case["gt"], align=True)
    if "".join(pieces) != case["gt"]:
        raise ValueError("Tokenizer text reconstruction differs from GT")
    start, end = local_frame_span(
        pieces, attention, case["start"], case["end"]
    )
    gt_score = local_read(nll.numpy(), start, end)
    candidates = []
    for candidate in case["candidates"]:
        changed, _, _ = scorer.frame_scores(observed, text=candidate["text"])
        if len(changed) != len(nll):
            raise ValueError("Candidates must share the same audio frame sequence")
        score = local_read(changed.numpy(), start, end)
        candidates.append(
            {
                **candidate,
                **score,
                "read_difference": score["read"] - gt_score["read"],
            }
        )
    cv = read_cv([gt_score["read"], *(row["read"] for row in candidates)])
    return {
        **case,
        "frame_start": start,
        "frame_end": end,
        "gt_score": gt_score,
        "candidate_scores": candidates,
        "read_cv": cv,
    }


def report(rows: list[dict], output: Path) -> None:
    lines = [
        "# LibriSpeech 同音替换的局部 READ CV",
        "",
        "每条样本使用 LibriSpeech test-clean 人工转录。局部区间由 GT 的 CosyVoice 注意力确定，并对 GT 与五个 CMU 音素完全一致的替换文本计算 READ。",
        "",
        r"每节的 CV 均直接由六个 READ 分数计算：$CV=s(R_0,\ldots,R_5)/\bar R$；$s$ 为样本标准差。",
        "",
    ]
    for index, row in enumerate(rows, 1):
        gt = row["gt_score"]
        lines.extend(
            [
                f"## {index}. {row['id']}",
                "",
                f"GT：{row['gt']}",
                "",
                "|类型|替换词|局部 READ|与 GT 的差|",
                "|---|---|---:|---:|",
                f"|GT|{row['source_word']}|{gt['read']:.4f}|0.0000|",
            ]
        )
        for candidate in row["candidate_scores"]:
            lines.append(
                f"|同音替换|{candidate['word']}|{candidate['read']:.4f}|"
                f"{candidate['read_difference']:.4f}|"
            )
        lines.extend(
            [
                "",
                f"局部音频帧：{gt['frames']}；READ CV：{row['read_cv']:.2%}。",
                "",
            ]
        )
    (output / "report.md").write_text("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("/mnt/gpfs_dataset_hdd/sjtu/data/asr/rawdata/LibriSpeech"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("exp/results/homophone-local-read-librispeech"),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = prepare(args.data)
    write_json(args.output / "cases.json", cases)

    from model.probability.cosyvoice import CosyVoice2AudioGivenText

    model = CosyVoice2AudioGivenText(device=args.device)
    rows = []
    destination = args.output / "results.jsonl"
    with destination.open("w") as handle:
        for index, case in enumerate(cases, 1):
            row = score_case(model, case)
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{index}/5 {case['id']} READ CV={row['read_cv']:.2%}", flush=True)
    report(rows, args.output)


if __name__ == "__main__":
    main()
