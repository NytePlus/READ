"""Direct continuation probe for a base Qwen2 checkpoint."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = Path(__file__).resolve().parents[1]

def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--qwen-dir", required=True, type=Path)
    p.add_argument("--questions", type=Path, default=ROOT / "exp/qwen2_knowledge_questions.json")
    p.add_argument("--output", type=Path, default=ROOT / "exp/results/qwen2_knowledge_results.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--template", choices=("raw", "cloze", "reference", "dictionary", "choice"), default="raw")
    args = p.parse_args()
    qs = json.loads(args.questions.read_text(encoding="utf-8"))
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.qwen_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.qwen_dir, torch_dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    rows = []
    for q in qs:
        candidates = ", ".join(q["candidates"]) if args.template == "choice" else ""
        prompt = q["prefix"] if args.template == "raw" else (f"Complete the sentence: {q['prefix']}" if args.template == "cloze" else (f"Reference text continuation: {q['prefix']}" if args.template == "reference" else (f"Dictionary entry definition: {q['prefix']} Headword:" if args.template == "dictionary" else f"Definition: {q['prefix']}\nCandidates: {candidates}\nCorrect candidate:")))
        batch = tok(prompt, return_tensors="pt").to(device)
        target_ids = tok(q["target"], add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        n = min(max(1, target_ids.shape[1] + 2), args.max_new_tokens)
        with torch.inference_mode():
            out = model.generate(**batch, do_sample=False, max_new_tokens=n, pad_token_id=tok.eos_token_id)
            logits = model(**{k: torch.cat([v, target_ids], dim=1) for k, v in batch.items()}).logits
        generated = tok.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        # Teacher-forced log probability of the complete target continuation.
        start = batch["input_ids"].shape[1] - 1
        target_logits = logits[0, start:start + target_ids.shape[1]]
        logp = torch.log_softmax(target_logits.float(), dim=-1).gather(1, target_ids[0, :, None]).sum().item()
        rows.append({**q, "generated": generated, "target_logprob": logp,
                     "correct": norm(generated).startswith(norm(q["target"]))})
    summary = {}
    for group in ("common", "rare"):
        rs = [r for r in rows if r["group"] == group]
        summary[group] = {"correct": sum(r["correct"] for r in rs), "total": len(rs)}
    summary["overall"] = {"correct": sum(r["correct"] for r in rows), "total": len(rows)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": str(args.qwen_dir), "device": str(device),
                                       "summary": summary, "results": rows},
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
