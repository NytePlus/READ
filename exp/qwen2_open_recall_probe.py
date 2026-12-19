"""Measure no-candidate open recall and paraphrase consistency."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def matches_alias(generated: str, aliases: list[str]) -> bool:
    output = normalize(generated)
    return any(output.startswith(normalize(alias)) for alias in aliases)


def count(rows: list[dict], key: str) -> dict:
    return {"correct": sum(bool(row[key]) for row in rows), "total": len(rows)}


def summarize(rows: list[dict]) -> dict:
    summary: dict[str, object] = {}
    for group in ("common", "rare", "overall"):
        selected = rows if group == "overall" else [row for row in rows if row["group"] == group]
        summary[group] = {
            "primary": count(selected, "primary_correct"),
            "all_phrasings_correct": count(selected, "all_phrasings_correct"),
            "exact_answer_agreement": count(selected, "exact_answer_agreement"),
            "correctness_agreement": count(selected, "correctness_agreement"),
            "phrasing_accuracy": {
                "correct": sum(row["correct_count"] for row in selected),
                "total": sum(row["prompt_count"] for row in selected),
            },
        }
    mapped = [row for row in rows if row["gold_status"] == "user_supplied_mapping"]
    summary["gold_status"] = {
        "verified": len(rows) - len(mapped),
        "user_supplied_mapping": len(mapped),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-dir", required=True, type=Path)
    parser.add_argument(
        "--questions",
        type=Path,
        default=ROOT / "exp/qwen2_open_recall_questions.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "exp/results/qwen2_open_recall_results.json",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()

    payload = json.loads(args.questions.read_text(encoding="utf-8"))
    items = payload["items"]
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.qwen_dir,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    rows = []
    for item in items:
        runs = []
        for prompt_index, prompt in enumerate(item["prompts"]):
            batch = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated = tokenizer.decode(
                output[0, batch["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            runs.append(
                {
                    "prompt_index": prompt_index,
                    "prompt": prompt,
                    "generated": generated,
                    "normalized": normalize(generated),
                    "correct": matches_alias(generated, item["aliases"]),
                }
            )

        correctness = [run["correct"] for run in runs]
        normalized_outputs = [run["normalized"] for run in runs]
        rows.append(
            {
                **{key: value for key, value in item.items() if key != "prompts"},
                "runs": runs,
                "primary_generated": runs[0]["generated"],
                "primary_correct": correctness[0],
                "correct_count": sum(correctness),
                "prompt_count": len(runs),
                "all_phrasings_correct": all(correctness),
                "correctness_agreement": len(set(correctness)) == 1,
                "exact_answer_agreement": len(set(normalized_outputs)) == 1,
            }
        )

    result = {
        "model": str(args.qwen_dir),
        "device": str(device),
        "decoding": {
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "generations_per_prompt": 1,
            "candidates": False,
            "voting": False,
        },
        "summary": summarize(rows),
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
