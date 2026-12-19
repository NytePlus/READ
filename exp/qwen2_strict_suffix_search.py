"""Beam-search answer-free formatting suffixes, then verify with greedy generation."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]


SAFE_PIECES = [
    " ",
    "\n",
    "\n\n",
    ":",
    ": ",
    "\nA:",
    "\nAnswer:",
    "\nanswer:",
    "\nName:",
    "\nTerm:",
    "\nResponse:",
    "\nOutput:",
    "\nCompletion:",
    "\nProper name:",
    "\nShort name:",
    "\nCommon name:",
    "\nCanonical name:",
    "\nOne word:",
    "\nLast word:",
    "\nEnglish name:",
    "\nFrench name:",
    "\nRussian term:",
    "\nLatin name:",
    "\nCharacter:",
    "\nCharacter name:",
    "\nTown:",
    "\nTown name:",
    "\nModern form:",
    "\nNovel:",
    "\nNovel title:",
    "\nBook title:",
    "\nGeneric name:",
    "\nInstitutional term:",
    "\nGroup name:",
    "\nEntity:",
    "\nTitle:",
    "\nSurname:",
    "\nPlace:",
    "\nPerson:",
    "\nInstitution:",
    "\nDrug:",
    "\nWord:",
    "\nThe answer is",
    "\nIt is",
    "\nNamed",
    "\nCalled",
    "\nResult:",
    "\nValue:",
    "\nCorrect:",
    "\n->",
    "\n=>",
    "\n=",
    "\n\"",
    "\n'",
    "\n-",
    "\n*",
    "\n### Answer\n",
    "\n[ANSWER]\n",
    "\n<answer>",
    "\n<name>",
    "\n<term>",
    "\t",
    " | ",
]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def matches_alias(generated: str, aliases: list[str]) -> bool:
    output = normalize(generated)
    return any(output.startswith(normalize(alias)) for alias in aliases)


def has_answer(prompt: str, aliases: list[str]) -> bool:
    normalized_prompt = f" {normalize(prompt)} "
    return any(f" {normalize(alias)} " in normalized_prompt for alias in aliases)


def target_completions(aliases: list[str]) -> list[str]:
    distinct = []
    seen = set()
    for alias in sorted(aliases, key=lambda value: len(normalize(value))):
        ascii_alias = unicodedata.normalize("NFKD", alias).encode("ascii", "ignore").decode()
        for value in (ascii_alias, f" {ascii_alias}", f'"{ascii_alias}'):
            if value not in seen:
                distinct.append(value)
                seen.add(value)
    return distinct


def score_prompts(
    prompts: list[str],
    completions: list[str],
    tokenizer,
    model,
    device: torch.device,
    batch_size: int,
) -> list[float]:
    examples = []
    for prompt_index, prompt in enumerate(prompts):
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        for completion in completions:
            completion_ids = tokenizer.encode(completion, add_special_tokens=False)
            if completion_ids:
                examples.append((prompt_index, prompt_ids, completion_ids))

    scores = [float("-inf")] * len(prompts)
    for offset in range(0, len(examples), batch_size):
        chunk = examples[offset:offset + batch_size]
        max_length = max(len(prompt_ids) + len(target_ids) for _, prompt_ids, target_ids in chunk)
        input_ids = torch.full(
            (len(chunk), max_length),
            tokenizer.eos_token_id,
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros_like(input_ids)
        boundaries = []
        for row, (_, prompt_ids, target_ids) in enumerate(chunk):
            full_ids = prompt_ids + target_ids
            input_ids[row, :len(full_ids)] = torch.tensor(full_ids, device=device)
            attention_mask[row, :len(full_ids)] = 1
            boundaries.append((len(prompt_ids), target_ids))
        with torch.inference_mode():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            log_probs = F.log_softmax(logits.float(), dim=-1)
        for row, (prompt_index, _, _) in enumerate(chunk):
            start, target_ids = boundaries[row]
            token_scores = [
                log_probs[row, start + token_offset - 1, token_id].item()
                for token_offset, token_id in enumerate(target_ids)
            ]
            score = sum(token_scores) / len(token_scores)
            scores[prompt_index] = max(scores[prompt_index], score)
    return scores


def greedy_generate(prompt: str, tokenizer, model, device: torch.device, max_new_tokens: int) -> str:
    batch = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        output[0, batch["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-dir", required=True, type=Path)
    parser.add_argument(
        "--questions",
        type=Path,
        default=ROOT / "exp/qwen2_strict_clue_sweep_v2.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "exp/results/qwen2_strict_suffix_search_results.json",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--beam-width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--score-batch-size", type=int, default=64)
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
        completions = target_completions(aliases)
        beam = list(dict.fromkeys(item["prompts"]))
        if any(has_answer(prompt, aliases) for prompt in beam):
            raise ValueError(f"answer leakage in initial prompts for {item['id']}")
        initial_scores = score_prompts(
            beam, completions, tokenizer, model, device, args.score_batch_size
        )
        beam = [
            prompt for _, prompt in sorted(zip(initial_scores, beam), reverse=True)[:args.beam_width]
        ]
        hit = None
        history = []
        for depth in range(args.depth + 1):
            verified = []
            for prompt in beam:
                generated = greedy_generate(
                    prompt, tokenizer, model, device, args.max_new_tokens
                )
                verified.append({"prompt": prompt, "generated": generated})
                if matches_alias(generated, aliases):
                    hit = {"depth": depth, "prompt": prompt, "generated": generated}
                    break
            history.append({"depth": depth, "beam": verified})
            if hit or depth == args.depth:
                break
            expanded = list(
                dict.fromkeys(prompt + piece for prompt in beam for piece in SAFE_PIECES)
            )
            expanded = [prompt for prompt in expanded if not has_answer(prompt, aliases)]
            scores = score_prompts(
                expanded, completions, tokenizer, model, device, args.score_batch_size
            )
            ranked = sorted(zip(scores, expanded), reverse=True)[:args.beam_width]
            beam = [prompt for _, prompt in ranked]
        rows.append(
            {
                "id": item["id"],
                "group": item["group"],
                "canonical": item["canonical"],
                "aliases": aliases,
                "hit": hit,
                "history": history,
            }
        )
        print(f"{item['id']}: {'hit' if hit else 'miss'}", flush=True)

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
        "search": {
            "beam_width": args.beam_width,
            "depth": args.depth,
            "safe_piece_count": len(SAFE_PIECES),
        },
        "items_with_hit": sum(row["hit"] is not None for row in rows),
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
