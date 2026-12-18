"""Greedy knowledge probe for the Qwen2-0.5B base checkpoint."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = Path(__file__).resolve().parents[1]
def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
def correct(response: str, answers: list[str]) -> bool:
    text = norm(response)
    if not text or "i don't know" in text or "not sure" in text:
        return False
    return any(norm(answer) in text for answer in answers)
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-dir", required=True, type=Path)
    parser.add_argument("--questions", type=Path, default=ROOT / "exp/qwen2_knowledge_questions.json")
    parser.add_argument("--output", type=Path, default=ROOT / "exp/results/qwen2_knowledge_results.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.qwen_dir, torch_dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    rows = []
    for question in questions:
        prompt = question["prompt"] + "\nAnswer:"
        batch = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            generated = model.generate(**batch, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.eos_token_id)
        response = tokenizer.decode(generated[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        rows.append({**question, "response": response, "correct": correct(response, question["answers"])})
    summary = {}
    for group in ("common", "rare"):
        group_rows = [row for row in rows if row["group"] == group]
        summary[group] = {"correct": sum(row["correct"] for row in group_rows), "total": len(group_rows)}
    summary["overall"] = {"correct": sum(row["correct"] for row in rows), "total": len(rows)}
    result = {"model": str(args.qwen_dir), "device": str(device), "summary": summary, "results": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
