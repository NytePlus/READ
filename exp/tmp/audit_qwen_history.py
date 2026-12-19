# Decode one free continuation for each distinct historical clue or scene on a Qwen base checkpoint.
# One input per frozen group, preferring recorded 0.5B hits. Counts use whole words.
# Model              Overall      Tuned 13      Other hits     No prior hit    Reviewed
# Qwen2-0.5B          26/267         13/13           13/13            0/241      25/256
# Qwen3-1.7B-Base     17/267          3/13            7/13            7/241      16/256
# Qwen2.5-3B          18/267          3/13            6/13            9/241      18/256
# Qwen2.5-7B          28/267          5/13            5/13           18/241      27/256
"""Run one model. The output is append-only, keyed by the exact prompt, and resumable."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = EXP / "qwen_recall_history/questions.json"


def uid(item, prompt):
    return hashlib.sha256((item + "\0" + prompt).encode()).hexdigest()[:24]


def input_rows(path):
    if path.suffix == ".json":
        # Each semantic representative gets its own continuation, independent of prompt length.
        for item in json.loads(path.read_bytes())["items"]:
            yield dict(item, eligible=True, set="primary")
    else:
        # Retain support for the archived prompt batches and the frozen worker inputs.
        with gzip.open(path, "rt", encoding="utf8") as file:
            yield from map(json.loads, file)


def read_questions(path, jobs, job, split=None):
    data = {}
    for q in input_rows(path):
        if not q["eligible"] or int(q["uid"][:8], 16) % jobs != job:
            continue
        if split and q["split"] != split:
            continue
        key = uid(q["id"], q["prompt"])
        if key != q["uid"] or key in data:
            raise ValueError(f"Invalid or duplicate uid {key}")
        data[key] = (q["prompt"], q.get("set") in {"primary", "reworded"})
    return data


def load_existing(path):
    # If preemption truncates the last write, discard just that incomplete line.
    seen = set()
    if path.exists():
        with path.open("rb+") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    f.truncate(offset)
                    break
                row = json.loads(line)
                key = row["uid"]
                if key in seen or not isinstance(row["generated"], str):
                    raise ValueError(f"Invalid output for {key}")
                seen.add(key)
    return seen


def batches(data, tokenizer, size, budget):
    singles = [key for key, (_, single) in data.items() if single]
    for key in singles:
        yield [key]
    bulk = sorted((key for key, (_, single) in data.items() if not single),
                  key=lambda key: (-len(data[key][0]), key))
    for start in range(0, len(bulk), 16384):
        keys = bulk[start:start + 16384]
        lens = tokenizer([data[key][0] for key in keys], return_length=True)["length"]
        lengths = dict(zip(keys, lens))
        keys.sort(key=lambda key: -lengths[key])
        i = 0
        while i < len(keys):
            n = max(1, min(size, budget // lengths[keys[i]]))
            yield keys[i:i + n]
            i += n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", help="Use one named split from the archive")
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--budget", type=int, default=12288, help="padded input tokens per batch")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--job", type=int, default=0)
    parser.add_argument("--device-map", type=json.loads)
    args = parser.parse_args()
    if not 0 <= args.job < args.jobs or min(args.batch_size, args.budget) < 1:
        parser.error("Invalid job or batch size")
    torch.set_num_threads(4)
    data = read_questions(args.questions, args.jobs, args.job, args.split)
    if not data:
        parser.error("No eligible prompts in this split or shard")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seen = load_existing(args.output)
    if not seen.issubset(data):
        raise ValueError("Output contains keys outside this dataset or shard")
    print("loaded", len(data), "already complete", len(seen), flush=True)
    if len(seen) == len(data):
        return
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map=args.device_map
    )
    if not args.device_map:
        model.to("cuda")
    model.eval()
    device = model.get_input_embeddings().weight.device
    print("GPU", torch.cuda.get_device_name(device), "model", model.config.model_type,
          "input", device, "dtype", model.dtype, "padding", tok.padding_side, flush=True)
    start = time.monotonic()
    last = 0.0
    n_new = 0

    @torch.inference_mode()
    def generate(keys):
        inputs = tok([data[key][0] for key in keys], padding=True, return_tensors="pt").to(device)
        out = model.generate(**inputs, do_sample=False, max_new_tokens=8,
                             pad_token_id=tok.eos_token_id)
        return tok.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def evaluate(keys, f):
        nonlocal n_new, last
        try:
            texts = generate(keys)
        except torch.cuda.OutOfMemoryError:
            if len(keys) == 1:
                raise
            texts = None
        if texts is None:
            torch.cuda.empty_cache()
            mid = len(keys) // 2
            print("split OOM", len(keys), flush=True)
            evaluate(keys[:mid], f)
            evaluate(keys[mid:], f)
            return
        if len(texts) != len(keys):
            raise RuntimeError("Wrong number of continuations")
        lines = []
        for key, text in zip(keys, texts):
            row = dict(uid=key, generated=text.strip(), batch_size=len(keys))
            lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.write("".join(lines))
        f.flush()
        seen.update(keys)
        n_new += len(keys)
        elapsed = time.monotonic() - start
        if elapsed - last >= 30 or n_new == len(keys) or len(seen) == len(data):
            print(f"{len(seen)}/{len(data)}  {n_new/elapsed:.2f}/s  {elapsed:.1f}s", flush=True)
            last = elapsed

    with args.output.open("a", encoding="utf8") as f:
        for group in batches(data, tok, args.batch_size, args.budget):
            keys = [key for key in group if key not in seen]
            if keys:
                evaluate(keys, f)
    if seen != set(data):
        raise RuntimeError("Missing generations")


if __name__ == "__main__":
    main()
