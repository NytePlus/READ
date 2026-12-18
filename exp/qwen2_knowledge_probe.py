"""Direct continuation probe with order-robust candidate decoding."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = Path(__file__).resolve().parents[1]

def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

def choice_prompt(question: dict, ordered: list[str], no_few_shot: bool) -> str:
    prefix = question["prefix"]
    candidates = ", ".join(ordered)
    style = question.get("prompt_style", "choice")
    if style == "flat":
        return ("Choose the candidate that completes the definition. "
                "Output only the candidate word. "
                f"Definition: {prefix} Candidates: {candidates} Answer:")
    if style == "candidate_first":
        return f"Candidates: {candidates}\nWrite the one candidate that correctly continues: {prefix}"
    if style == "plain":
        return f"{prefix}\nCandidates: {candidates}\nAnswer:"
    if style == "question":
        return ("Question: Which candidate correctly completes this fact?\n"
                f"{prefix}\nOptions: {candidates}\nAnswer:")
    if style == "markdown":
        return f"### Question\n{prefix}\n### Options\n- " + "\n- ".join(ordered) + "\n### Answer\n"
    if style == "possible":
        return f"{prefix}\nThe possible completions are {candidates}.\nThe correct completion is"
    if style != "choice":
        raise ValueError(f"Unknown prompt_style: {style}")
    intro = "" if no_few_shot else ("Example: Definition: the capital of France. Candidates: Paris, London, Rome. Answer: Paris\n"
                                     "Example: Definition: the largest planet. Candidates: Mars, Jupiter, Venus. Answer: Jupiter\n")
    return (f"{intro}Choose the candidate that completes the definition. "
            "Output only the candidate word.\n"
            f"Definition: {prefix}\nCandidates: {candidates}\nAnswer:")

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--qwen-dir", required=True, type=Path)
    p.add_argument("--questions", type=Path, default=ROOT / "exp/qwen2_knowledge_questions.json")
    p.add_argument("--output", type=Path, default=ROOT / "exp/results/qwen2_knowledge_results.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--template", choices=("raw", "cloze", "reference", "dictionary", "choice"), default="raw")
    p.add_argument("--candidate-rotations", type=int, default=3)
    p.add_argument("--no-few-shot", action="store_true", help="Omit unrelated demonstration examples in choice prompts.")
    args = p.parse_args()
    qs = json.loads(args.questions.read_text(encoding="utf-8"))
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.qwen_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.qwen_dir, torch_dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    rows = []
    for q in qs:
        candidates = q.get("candidates", [])
        n_runs = args.candidate_rotations if args.template == "choice" and candidates else 1
        runs = []
        for shift in range(n_runs):
            ordered = candidates[shift:] + candidates[:shift]
            if args.template == "raw":
                prompt = q["prefix"]
            elif args.template == "cloze":
                prompt = f"Complete the sentence: {q['prefix']}"
            elif args.template == "reference":
                prompt = f"Reference text continuation: {q['prefix']}"
            elif args.template == "dictionary":
                prompt = f"Dictionary entry definition: {q['prefix']} Headword:"
            else:
                prompt = choice_prompt(q, ordered, args.no_few_shot)
            batch = tok(prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                out = model.generate(**batch, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tok.eos_token_id)
            generated = tok.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            runs.append({"order": ordered, "generated": generated, "correct": norm(generated).startswith(norm(q["target"]))})
        correct = sum(r["correct"] for r in runs) >= (len(runs) + 1) // 2
        rows.append({**q, "runs": runs, "generated": runs[0]["generated"], "correct": correct})
    summary = {}
    for group in ("common", "rare"):
        rs = [r for r in rows if r["group"] == group]
        summary[group] = {"correct": sum(r["correct"] for r in rs), "total": len(rs)}
    summary["overall"] = {"correct": sum(r["correct"] for r in rows), "total": len(rows)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": str(args.qwen_dir), "device": str(device), "summary": summary, "results": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
