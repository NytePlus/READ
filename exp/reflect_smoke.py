"""Tune and evaluate context-aware REFLECT on five LibriSpeech utterances."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from eval.scoring import READScore, REFLECTScore
from eval.wer import edits
from utils import normalizer
from model.audio import Audio


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def context_before(case: dict) -> str:
    """All consecutive earlier utterances in the same LibriSpeech chapter."""
    audio = Path(case["audio"])
    transcript = next(audio.parent.glob("*.trans.txt"))
    previous = []
    for line in transcript.read_text().splitlines():
        utterance, text = line.split(maxsplit=1)
        if utterance == case["id"]:
            return "\n".join(previous)
        previous.append(text)
    raise ValueError(f"{case['id']} is absent from {transcript}")


def load_audio(case: dict) -> Audio:
    waveform, rate = sf.read(case["audio"], dtype="float32")
    return Audio(torch.from_numpy(waveform), rate)


def corpus_wer(cases: list[dict], hypotheses: list[str]) -> float:
    errors = total = 0
    for case, hypothesis in zip(cases, hypotheses, strict=True):
        reference = normalizer.wer(case["gt"])
        errors += edits(reference, normalizer.wer(hypothesis))
        total += len(reference)
    return 100 * errors / total


def generate_nbest(cases: list[dict], output: Path, device: str) -> list[list[str]]:
    path = output / "nbest.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = [
        [candidate["text"] for candidate in case["candidates"]] + [case["gt"]]
        for case in cases
    ]
    write_json(path, rows)
    return rows


def score_candidates(
    cases: list[dict], nbest: list[list[str]], output: Path, device: str
) -> list[dict]:
    path = output / "scores.json"
    if path.exists():
        return json.loads(path.read_text())
    from model.probability.cosyvoice import CosyVoice2AudioGivenText
    from model.probability.qwen import Qwen2BaseTextPrior

    acoustic_model = CosyVoice2AudioGivenText(device=device)
    text_prior = Qwen2BaseTextPrior(device=device)
    scorer = REFLECTScore(READScore(acoustic_model), text_prior, lambda_=0)
    rows = []
    for index, (case, texts) in enumerate(zip(cases, nbest, strict=True), 1):
        audio = load_audio(case)
        context = context_before(case)
        candidates = []
        for text in texts:
            acoustic, language, _, _ = scorer.components(
                audio, text=text, context=context
            )
            candidates.append({
                "text": text,
                "read": float(acoustic.sum()),
                "context_text_nll": float(language.sum()),
            })
        rows.append({
            "id": case["id"], "gt": case["gt"], "context": context,
            "candidates": candidates,
        })
        print(f"REFLECT components {index}/5", flush=True)
    write_json(path, rows)
    return rows


def select(rows: list[dict], lambda_: float) -> list[str]:
    scorer = REFLECTScore(lambda_=lambda_)
    selected = []
    for row in rows:
        candidates = row["candidates"]
        index = scorer.select(
            [c["read"] for c in candidates],
            [c["context_text_nll"] for c in candidates],
        )
        selected.append(candidates[index]["text"])
    return selected


def evaluate(cases: list[dict], nbest: list[list[str]], rows: list[dict], output: Path):
    grid = [0.0, *np.geomspace(1e-3, 100.0, 1001).tolist()]
    trials = [(corpus_wer(cases, select(rows, value)), value) for value in grid]
    reflect_wer, lambda_ = min(trials)
    first = corpus_wer(cases, [texts[0] for texts in nbest])
    second = corpus_wer(cases, [texts[1] for texts in nbest])
    read = corpus_wer(cases, select(rows, 0.0))
    oracle = corpus_wer(cases, [
        min(texts, key=lambda text: edits(normalizer.wer(case["gt"]), normalizer.wer(text)))
        for case, texts in zip(cases, nbest, strict=True)
    ])
    selected = select(rows, lambda_)
    result = {
        "lambda": lambda_, "first_wer": first, "second_wer": second,
        "read_wer": read, "reflect_wer": reflect_wer, "oracle_wer": oracle,
        "selected": selected,
    }
    write_json(output / "summary.json", result)

    lines = [
        "# REFLECT smoke experiment", "",
        "数据为前述 5 条 LibriSpeech test-clean 音频；每条候选集由 5 个同音错误文本和 GT 组成。1st/2nd 是按 CMU 候选词频排列的前两项，不代表真实 ASR beam 排名。",
        "同一 chapter 中目标音频之前的连续人工转录组成上下文 C。Qwen2-0.5B base 只对当前候选 token 计分。", "",
        r"REFLECT 将每个 Qwen token 的 $-\log p(x_i\mid C,x_{<i})$ 按字符覆盖映射到 CosyVoice 文字 token，再按单调注意力路径均分到对应音频帧，与逐帧 READ 相加。映射前后语言 NLL 总和保持不变。", "",
        f"在同一 smoke 集上搜索 λ∈{{0}}∪logspace(10⁻³,10²,1001)，最优 λ={lambda_:.6g}。该结果是训练集内优化，不是独立测试估计。", "",
        f"READ-only WER：{read:.2f}；REFLECT WER：{reflect_wer:.2f}。", "",
    ]
    for case, texts, chosen in zip(cases, nbest, selected, strict=True):
        row = next(item for item in rows if item["id"] == case["id"])
        lines.extend([
            f"## {case['id']}", "", f"CONTEXT: {row['context'].replace(chr(10), ' ')}", "", f"GT：{case['gt']}", "",
            f"REFLECT：{chosen}", "",
            "|Rank|Constructed candidate|READ|Context text NLL|",
            "|---:|---|---:|---:|",
        ])
        for rank, candidate in enumerate(row["candidates"], 1):
            if rank <= len(case["candidates"]):
                replacement = case["candidates"][rank - 1]
                start = case["start"]
                end = start + len(replacement["word"])
                text = (
                    replacement["text"][:start]
                    + f"**{replacement['word']}**"
                    + replacement["text"][end:]
                )
                rank_label = str(rank)
            else:
                start, end = case["start"], case["end"]
                text = case["gt"][:start] + f"**{case['source_word']}**" + case["gt"][end:]
                rank_label = f"{rank} (GT)"
            lines.append(
                f"|{rank_label}|{text}|{candidate['read']:.4f}|"
                f"{candidate['context_text_nll']:.4f}|"
            )
        lines.append("")
    lines.extend([
        "| Dataset | 1st | 2nd | Rescoring w/ READ | Rescoring w/ REFLECT | Oracle |",
        "| ------- | --- | --- | ----------------- | -------------------- | ------ |",
        f"| smoke | {first:.2f} | {second:.2f} | {read:.2f} | {reflect_wer:.2f} | {oracle:.2f} |",
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", type=Path,
        default=Path("exp/results/homophone-local-read-librispeech/cases.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("exp/results/reflect-smoke")
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.cases.read_text())
    if len(cases) != 5:
        raise ValueError("REFLECT smoke requires exactly five cases")
    nbest = generate_nbest(cases, args.output, args.device)
    rows = score_candidates(cases, nbest, args.output, args.device)
    print(json.dumps(evaluate(cases, nbest, rows, args.output)), flush=True)


if __name__ == "__main__":
    main()
