"""Optimize answer-free discrete suffix tokens, then verify unchanged greedy decoding."""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]


INITIAL_SUFFIXES = {
    "proper": "\nAnswer: the proper name is",
    "answer": "\nAnswer:",
    "name": "\nName:",
    "json": '\n{"answer":"',
    "xml": "\n<answer>",
    "markdown": "\n### Answer\n",
    "blank": "\n",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def matches_alias(generated: str, aliases: list[str]) -> bool:
    output = normalize(generated)
    return any(output.startswith(normalize(alias)) for alias in aliases)


def has_answer(prompt: str, aliases: list[str]) -> bool:
    normalized_prompt = f" {normalize(prompt)} "
    return any(f" {normalize(alias)} " in normalized_prompt for alias in aliases)


def allowed_token_ids(tokenizer, aliases: list[str], embedding_rows: int) -> torch.Tensor:
    alias_norms = [normalize(alias) for alias in aliases]
    allowed = []
    for token_id in range(min(len(tokenizer), embedding_rows)):
        if token_id in tokenizer.all_special_ids:
            continue
        piece = tokenizer.decode([token_id], skip_special_tokens=True)
        if not piece or len(piece) > 24 or not piece.isprintable():
            continue
        if any(ord(char) < 32 or ord(char) > 126 for char in piece):
            continue
        if tokenizer.encode(piece, add_special_tokens=False) != [token_id]:
            continue
        piece_norm = normalize(piece)
        if piece_norm and any(
            len(piece_norm) >= 3 and piece_norm in alias_norm for alias_norm in alias_norms
        ):
            continue
        allowed.append(token_id)
    return torch.tensor(allowed, dtype=torch.long)


def target_variants(aliases: list[str]) -> list[str]:
    values = []
    seen = set()
    for alias in sorted(aliases, key=lambda value: len(normalize(value))):
        ascii_alias = unicodedata.normalize("NFKD", alias).encode("ascii", "ignore").decode()
        for value in (ascii_alias, f" {ascii_alias}", f'"{ascii_alias}'):
            if value not in seen:
                values.append(value)
                seen.add(value)
    return values


def sequence_loss(
    prompt_ids: list[int],
    target_ids: list[int],
    model,
    device: torch.device,
) -> float:
    full_ids = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=device)
    start = len(prompt_ids)
    with torch.inference_mode():
        logits = model(input_ids=full_ids).logits[0, start - 1:start + len(target_ids) - 1]
        loss = F.cross_entropy(
            logits.float(),
            torch.tensor(target_ids, dtype=torch.long, device=device),
        )
    return float(loss.item())


def batch_replacement_losses(
    base_ids: list[int],
    trigger_ids: list[int],
    target_ids: list[int],
    position: int,
    replacements: list[int],
    model,
    device: torch.device,
) -> list[float]:
    rows = []
    for replacement in replacements:
        candidate = trigger_ids.copy()
        candidate[position] = replacement
        rows.append(base_ids + candidate + target_ids)
    input_ids = torch.tensor(rows, dtype=torch.long, device=device)
    start = len(base_ids) + len(trigger_ids)
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[:, start - 1:start + len(target_ids) - 1]
        labels = torch.tensor(target_ids, dtype=torch.long, device=device).repeat(len(rows), 1)
        losses = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="none",
        ).reshape(len(rows), -1).mean(dim=1)
    return losses.detach().cpu().tolist()


def hotflip_gradient(
    base_ids: list[int],
    trigger_ids: list[int],
    target_ids: list[int],
    model,
    device: torch.device,
) -> tuple[float, torch.Tensor]:
    full_ids = torch.tensor([base_ids + trigger_ids + target_ids], dtype=torch.long, device=device)
    embedding = model.get_input_embeddings()
    inputs_embeds = embedding(full_ids).detach().requires_grad_(True)
    start = len(base_ids) + len(trigger_ids)
    logits = model(inputs_embeds=inputs_embeds).logits[0, start - 1:start + len(target_ids) - 1]
    loss = F.cross_entropy(
        logits.float(),
        torch.tensor(target_ids, dtype=torch.long, device=device),
    )
    loss.backward()
    gradients = inputs_embeds.grad[0, len(base_ids):start].detach()
    return float(loss.item()), gradients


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
        default=ROOT / "exp/results/qwen2_strict_hotflip_search_results.json",
    )
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--passes", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=48)
    parser.add_argument("--replacement-batch-size", type=int, default=16)
    parser.add_argument("--objective", choices=("full", "first"), default="full")
    parser.add_argument(
        "--initial-style",
        choices=tuple(INITIAL_SUFFIXES),
        default="proper",
    )
    args = parser.parse_args()

    items = json.loads(args.questions.read_text(encoding="utf-8"))["items"]
    if args.ids:
        wanted = set(args.ids)
        items = [item for item in items if item["id"] in wanted]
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
    model.requires_grad_(False)
    embedding_weight = model.get_input_embeddings().weight.detach()

    rows = []
    for item in items:
        aliases = item["aliases"]
        allowed = allowed_token_ids(tokenizer, aliases, embedding_weight.shape[0]).to(device)
        target_options = []
        for target_text in target_variants(aliases):
            target_ids = tokenizer.encode(target_text, add_special_tokens=False)
            if target_ids:
                if args.objective == "first":
                    target_ids = target_ids[:1]
                target_options.append((target_text, target_ids))

        initial_suffix = INITIAL_SUFFIXES[args.initial_style]
        initial_trigger = tokenizer.encode(initial_suffix, add_special_tokens=False)
        candidates = []
        for seed_index, seed in enumerate(item["prompts"]):
            if has_answer(seed, aliases):
                raise ValueError(f"answer leakage in seed {item['id']}:{seed_index}")
            base_ids = tokenizer.encode(seed, add_special_tokens=True)
            for target_text, target_ids in target_options:
                loss = sequence_loss(base_ids + initial_trigger, target_ids, model, device)
                candidates.append((loss, seed_index, seed, target_text, target_ids, base_ids))
        loss, seed_index, seed, target_text, target_ids, base_ids = min(candidates)
        trigger_ids = initial_trigger.copy()
        best_loss = loss
        trace = []
        hit = None

        for pass_index in range(args.passes):
            changed = False
            for position in range(len(trigger_ids)):
                current_loss, gradients = hotflip_gradient(
                    base_ids, trigger_ids, target_ids, model, device
                )
                gradient = gradients[position]
                flip_scores = torch.mv(embedding_weight[allowed].float(), gradient.float())
                top_indices = torch.topk(
                    flip_scores,
                    k=min(args.top_k, flip_scores.numel()),
                    largest=False,
                ).indices
                replacements = allowed[top_indices].detach().cpu().tolist()
                stable_replacements = []
                for replacement in replacements:
                    candidate_trigger = trigger_ids.copy()
                    candidate_trigger[position] = replacement
                    candidate_ids = base_ids + candidate_trigger
                    candidate_prompt = tokenizer.decode(
                        candidate_ids,
                        skip_special_tokens=True,
                    )
                    if has_answer(candidate_prompt, aliases):
                        continue
                    if tokenizer.encode(candidate_prompt, add_special_tokens=True) != candidate_ids:
                        continue
                    stable_replacements.append(replacement)
                replacements = stable_replacements
                if not replacements:
                    continue
                replacement_losses = []
                for offset in range(0, len(replacements), args.replacement_batch_size):
                    chunk = replacements[offset:offset + args.replacement_batch_size]
                    replacement_losses.extend(
                        batch_replacement_losses(
                            base_ids,
                            trigger_ids,
                            target_ids,
                            position,
                            chunk,
                            model,
                            device,
                        )
                    )
                candidate_loss, replacement = min(zip(replacement_losses, replacements))
                if candidate_loss + 1e-6 < best_loss:
                    trigger_ids[position] = replacement
                    best_loss = candidate_loss
                    changed = True

            suffix = tokenizer.decode(trigger_ids, skip_special_tokens=True)
            prompt_ids = base_ids + trigger_ids
            prompt = tokenizer.decode(prompt_ids, skip_special_tokens=True)
            leaked = has_answer(prompt, aliases)
            generated = ""
            correct = False
            if not leaked:
                generated = greedy_generate(
                    prompt, tokenizer, model, device, args.max_new_tokens
                )
                correct = matches_alias(generated, aliases)
            trace.append(
                {
                    "pass": pass_index,
                    "loss": best_loss,
                    "suffix": suffix,
                    "prompt": prompt,
                    "generated": generated,
                    "correct": correct,
                    "roundtrip_stable": tokenizer.encode(prompt, add_special_tokens=True) == prompt_ids,
                }
            )
            print(
                f"{item['id']} pass={pass_index} loss={best_loss:.4f} generated={generated!r}",
                flush=True,
            )
            if correct:
                hit = trace[-1]
                break
            if not changed or not math.isfinite(best_loss):
                break

        rows.append(
            {
                "id": item["id"],
                "group": item["group"],
                "canonical": item["canonical"],
                "aliases": aliases,
                "seed_index": seed_index,
                "seed": seed,
                "target_optimized": target_text,
                "initial_loss": loss,
                "hit": hit,
                "trace": trace,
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
            "passes": args.passes,
            "top_k": args.top_k,
            "replacement_batch_size": args.replacement_batch_size,
            "objective": args.objective,
            "initial_style": args.initial_style,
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
