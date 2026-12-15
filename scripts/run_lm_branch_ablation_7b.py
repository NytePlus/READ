import json, math, os, re, sys
from collections import Counter
from pathlib import Path
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
WT = ROOT / ".worktrees/refine-audio-text-abstractions"
RUN = ROOT / "exp/results/reflect-full"
DATA = ROOT / "data"
sys.path.insert(0, str(WT))

os.environ["HF_HUB_OFFLINE"] = "1"
from model.probability.qwen import Qwen2BaseTextPrior

SHARD = int(sys.argv[1])
NUM_SHARDS = int(sys.argv[2])
DEV = ("LS-dev-clean", "LS-dev-other", "TEDLIUM3-dev")
TEST = ("LS-clean", "LS-other", "TEDLIUM3-test")

TOKEN_RE = re.compile(r"[a-z0-9']+")
STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "that", "for", "on", "with", "as", "was", "were", "be", "are", "this", "at", "by", "from", "but", "not", "you", "i", "he", "she", "we", "they", "his", "her", "my", "our", "their", "have", "had", "has", "do", "did", "so", "if", "all", "no", "yes"}

def tokenize_kw(text):
    return [w for w in TOKEN_RE.findall(text.lower()) if len(w) > 1 and w not in STOP]

def load_manifest(ds):
    return [json.loads(line) for line in (DATA / f"{ds}.jsonl").open(encoding="utf-8") if line.strip()]

def load_stage(ds, stage):
    rows = {}
    for f in sorted((RUN / ds).glob(f"{stage}.*.jsonl")):
        for line in f.open(encoding="utf-8"):
            if line.endswith("\n"):
                r = json.loads(line); rows[r["id"]] = r
    return rows

def build_history_lists(ds, manifest):
    is_ted = ds.startswith("TEDLIUM3")
    hist = {}
    per_utt = {}
    for row in manifest:
        uid = row["id"]
        group = uid.rsplit("-", 1)[0] if is_ted else "-".join(uid.split("-")[:2])
        prev = hist.setdefault(group, [])
        per_utt[uid] = list(prev)
        prev.append(row["text"])
    return per_utt

def select_relevant(prev_utts, query_text, k):
    if len(prev_utts) <= k:
        return "\n".join(prev_utts)
    q_toks = set(tokenize_kw(query_text))
    if not q_toks:
        return "\n".join(prev_utts[-k:])
    # TF-IDF cosine-like overlap with IDF over prev_utts; tie-break by recency
    n_docs = len(prev_utts)
    doc_toks = [Counter(tokenize_kw(u)) for u in prev_utts]
    df = Counter()
    for c in doc_toks:
        for w in c:
            df[w] += 1
    scored = []
    for idx, c in enumerate(doc_toks):
        score = sum(c[w] * math.log((n_docs + 1.0) / (df[w] + 1.0) + 1.0) for w in q_toks if w in c)
        # normalize mildly by doc length
        score /= (sum(c.values()) ** 0.5 + 1.0)
        scored.append((score, idx))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    picked_indices = sorted(idx for _, idx in scored[:k])
    return "\n".join(prev_utts[i] for i in picked_indices)

prior = Qwen2BaseTextPrior(model_name=str(ROOT / "weights/Qwen2.5-7B"), device="cuda")

@torch.inference_mode()
def score_texts(texts, ctx):
    cache = {}
    nlls = []
    for t in texts:
        if t not in cache:
            cache[t] = 0.0 if not t else float(-prior.log_probs(t, context=ctx, include_eos=False).sum())
        nlls.append(cache[t])
    return nlls

out_dir = RUN / "lm_branch_7b"
out_dir.mkdir(parents=True, exist_ok=True)

for ds in DEV + TEST:
    is_dev = ds in DEV
    manifest = load_manifest(ds)
    nb = load_stage(ds, "nbest")
    rd = load_stage(ds, "read_norm")
    histories = build_history_lists(ds, manifest) if is_dev else None

    out_path = out_dir / f"{ds}.{SHARD}-of-{NUM_SHARDS}.jsonl"
    seen = set()
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            if line.endswith("\n"):
                seen.add(json.loads(line)["id"])

    with out_path.open("a", encoding="utf-8") as fh:
        done = len(seen)
        for idx, row in enumerate(manifest):
            if idx % NUM_SHARDS != SHARD:
                continue
            uid = row["id"]
            if uid in seen:
                continue
            # Only score utterances where admissible set A = {0} U {k : R_k <= R_0} has >=2 candidates!
            R = rd[uid]["scores"]
            if not any(R[k] <= R[0] for k in range(1, len(R))):
                continue
            texts = nb[uid]["texts"]
            rec = {"id": uid, "k0": score_texts(texts, "")}
            if is_dev:
                prev = histories[uid]
                query = texts[0]
                for k in (1, 3, 5, 10):
                    ctx_rec = "\n".join(prev[-k:]) if prev else ""
                    rec[f"recent_{k}"] = score_texts(texts, ctx_rec)
                for k in (3, 5, 10):
                    ctx_rel = select_relevant(prev, query, k) if prev else ""
                    rec[f"relevant_{k}"] = score_texts(texts, ctx_rel)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done += 1
            if done % 100 == 0:
                print(f"[7b-lm-ablate] {ds} shard {SHARD}: {done}", flush=True)
    print(f"[7b-lm-ablate] {ds} shard {SHARD}: DONE", flush=True)

