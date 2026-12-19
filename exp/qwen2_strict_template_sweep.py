"""Search formatting-only prompt variants for strict no-answer open recall."""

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


def format_variants(seed: str) -> list[tuple[str, str]]:
    escaped = json.dumps(seed, ensure_ascii=False)
    return [
        ("seed", seed),
        ("answer", f"{seed}\nAnswer:"),
        ("short_answer", f"{seed}\nA:"),
        ("name", f"{seed}\nName:"),
        ("term", f"{seed}\nTerm:"),
        ("response", f"{seed}\nResponse:"),
        ("answer_is", f"{seed}\nThe answer is"),
        ("named", f"{seed}\nIt is named"),
        ("arrow", f"{seed}\n->"),
        ("equals", f"{seed}\n="),
        ("qa", f"Q: {seed}\nA:"),
        ("question_answer", f"Question: {seed}\nAnswer:"),
        ("trivia", f"Trivia: {seed}\nAnswer:"),
        ("reference", f"Reference question: {seed}\nResponse:"),
        ("markdown", f"### Question\n{seed}\n### Answer\n"),
        ("brackets", f"[QUESTION]\n{seed}\n[ANSWER]\n"),
        ("xml", f"<question>{seed}</question><answer>"),
        ("json", f'{{"question": {escaped}, "answer": "'),
        ("definition", f"Definition: {seed}\nHeadword:"),
        ("completion", f"Complete with the proper name: {seed}\nCompletion:"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-dir", required=True, type=Path)
    parser.add_argument(
        "--questions",
        type=Path,
        default=ROOT / "exp/qwen2_strict_open_recall_search.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "exp/results/qwen2_strict_template_sweep_results.json",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()

    items = json.loads(args.questions.read_text(encoding="utf-8"))["items"]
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
        aliases = item["aliases"]
        normalized_aliases = [normalize(alias) for alias in aliases]
        attempts = []
        hits = []
        for seed_index, seed in enumerate(item["prompts"]):
            for format_name, prompt in format_variants(seed):
                normalized_prompt = f" {normalize(prompt)} "
                if any(f" {alias} " in normalized_prompt for alias in normalized_aliases):
                    raise ValueError(
                        f"answer leakage in {item['id']} seed={seed_index} format={format_name}"
                    )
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
                attempt = {
                    "seed_index": seed_index,
                    "format": format_name,
                    "prompt": prompt,
                    "generated": generated,
                    "correct": matches_alias(generated, aliases),
                }
                attempts.append(attempt)
                if attempt["correct"]:
                    hits.append(attempt)
        rows.append(
            {
                "id": item["id"],
                "group": item["group"],
                "canonical": item["canonical"],
                "aliases": aliases,
                "attempt_count": len(attempts),
                "hit_count": len(hits),
                "hits": hits,
                "attempts": attempts,
            }
        )
        print(f"{item['id']}: {len(hits)}/{len(attempts)}", flush=True)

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
        "items_with_hit": sum(bool(row["hits"]) for row in rows),
        "total_items": len(rows),
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"items_with_hit": result["items_with_hit"], "total_items": len(rows)},
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
