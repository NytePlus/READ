import json, os, sys
from pathlib import Path
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
WT = ROOT / ".worktrees/refine-audio-text-abstractions"
RUN = ROOT / "exp/results/reflect-full"
DATA = ROOT / "data"
sys.path.insert(0, str(WT))

from model.probability.cosyvoice import CosyVoice2NextTokenPrior

SHARD = int(sys.argv[1])
NUM_SHARDS = int(sys.argv[2])
DEV = ("LS-dev-clean", "LS-dev-other", "TEDLIUM3-dev")
TEST = ("LS-clean", "LS-other", "TEDLIUM3-test")

def load_manifest(ds):
    return [json.loads(line) for line in (DATA / f"{ds}.jsonl").open(encoding="utf-8") if line.strip()]

def load_stage(ds, stage):
    rows = {}
    for f in sorted((RUN / ds).glob(f"{stage}.*.jsonl")):
        for line in f.open(encoding="utf-8"):
            if line.endswith("\n"):
                r = json.loads(line); rows[r["id"]] = r
    return rows

def build_contexts(ds, manifest):
    is_ted = ds.startswith("TEDLIUM3")
    hist = {}
    ctxs = {}
    for row in manifest:
        uid = row["id"]
        group = uid.rsplit("-", 1)[0] if is_ted else "-".join(uid.split("-")[:2])
        prev = hist.setdefault(group, [])
        ctxs[uid] = "\n".join(prev)
        prev.append(row["text"])
    return ctxs

prior = CosyVoice2NextTokenPrior(model_dir=ROOT / "weights/CosyVoice2-0.5B", device="cuda")
tok = prior.tokenizer
model = prior.model
bos_id = prior.bos_id
device = model.get_input_embeddings().weight.device

@torch.inference_mode()
def nll_with_context(text: str, context: str) -> float:
    if not text:
        return 0.0
    prefix_text = (context + "\n") if context else ""
    full_ids = tok(prefix_text + text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    ctx_ids = tok(prefix_text, add_special_tokens=False, return_tensors="pt").input_ids[0] if prefix_text else full_ids[:0]
    # Keep last 2048 tokens if very long
    if len(full_ids) > 2048:
        drop = len(full_ids) - 2048
        full_ids = full_ids[drop:]
        start = max(0, len(ctx_ids) - drop)
    else:
        start = len(ctx_ids)
    if start >= len(full_ids):
        return 0.0
    inputs = torch.cat((torch.tensor([bos_id], dtype=torch.long), full_ids)).unsqueeze(0).to(device)
    hidden = model.model(input_ids=inputs, use_cache=False).last_hidden_state[:, :-1]
    # Only compute lm_head on target positions [start : len(full_ids)]
    target_hidden = hidden[:, start:, :]
    target_ids = full_ids[start:].to(device)
    logits = model.lm_head(target_hidden).float()
    lp = logits.log_softmax(dim=-1)[0].gather(-1, target_ids.unsqueeze(-1)).reshape(-1)
    return float(-lp.sum().cpu())

out_dir = RUN / "lm_cosyvoice_05b"
out_dir.mkdir(parents=True, exist_ok=True)

for ds in DEV + TEST:
    manifest = load_manifest(ds)
    nb = load_stage(ds, "nbest")
    rd = load_stage(ds, "read_norm")
    ctxs = build_contexts(ds, manifest)
    out_path = out_dir / f"{ds}.{SHARD}-of-{NUM_SHARDS}.jsonl"
    seen = set()
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            if line.endswith("\n"):
                seen.add(json.loads(line)["id"])
    with out_path.open("a", encoding="utf-8") as fh:
        for idx, row in enumerate(manifest):
            if idx % NUM_SHARDS != SHARD:
                continue
            uid = row["id"]
            if uid in seen:
                continue
            R = rd[uid]["scores"]
            if not any(R[k] <= R[0] for k in range(1, len(R))):
                continue
            texts = nb[uid]["texts"]
            ctx = ctxs[uid]
            c_ctx, c_0 = {}, {}
            nll_ctx, nll_0 = [], []
            for t in texts:
                if t not in c_ctx:
                    c_ctx[t] = nll_with_context(t, ctx)
                    c_0[t] = nll_with_context(t, "")
                nll_ctx.append(c_ctx[t])
                nll_0.append(c_0[t])
            fh.write(json.dumps({"id": uid, "ctx": nll_ctx, "noctx": nll_0}, ensure_ascii=False) + "\n")
            fh.flush()
    print(f"[cosy-lm] {ds} shard {SHARD}: DONE", flush=True)

