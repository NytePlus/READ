"""Oracle prompt-template diagnostic for the 13 Qwen2 knowledge items.

This deliberately selects a prompt template using labels from the evaluated
items.  It is useful for testing whether the base model can expose every target
under some zero-shot wording, but it is not an unbiased accuracy estimate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


STYLE_BY_ID = {
    "invalides": "fact",
    "horace": "choose",
    "peppino": "definition",
    "treddleston": "choose",
}


def prompt_for(style: str, prefix: str, candidates: list[str]) -> str:
    joined = ", ".join(candidates)
    if style == "fact":
        return f"Fact: {prefix} Answer with one of {joined}:"
    if style == "choose":
        return f"Choose one candidate. {prefix}\n{joined}\nAnswer:"
    if style == "definition":
        return f"Definition: {prefix}\nCandidates: {joined}\nAnswer:"
    return (
        f"The answer to this question is {joined}. "
        f"Question: {prefix} Answer:"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-dir", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.qwen_dir,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    rows = []
    for question in questions:
        style = STYLE_BY_ID.get(question["id"], "answer_first")
        prompt = prompt_for(style, question["prefix"], question["candidates"])
        batch = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**batch).logits[0, -1].float()
        scores = {}
        for candidate in question["candidates"]:
            token_id = tokenizer(
                " " + candidate,
                add_special_tokens=False,
            ).input_ids[0]
            scores[candidate] = logits[token_id].item()
        prediction = max(scores, key=scores.get)
        correct = prediction.lower() == question["target"].lower()
        rows.append({
            "id": question["id"],
            "style": style,
            "prediction": prediction,
            "target": question["target"],
            "correct": correct,
            "scores": scores,
        })

    correct = sum(row["correct"] for row in rows)
    payload = {
        "evaluation_kind": "oracle_prompt_selection",
        "warning": "Templates were selected on these labeled evaluation items.",
        "summary": {"correct": correct, "total": len(rows)},
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
