"""
实验目的：在 SWBD-test（hub5e_00，1,766 条）上检验去除残缺词与结巴重复对已有模型 WER 的影响并排查 NeMo 偏高原因（脚本第二阶段 Parakeet 推理因宿主机 .nemo312 依赖冲突失败，拆至 exp4a_swbd_parakeet_only.py 在 Docker 中运行）。

原始实验结果（已归档会话 #2 task-168.log，SWBD-test hub5e_00 全量 n=1766，指标为 WER%）：
| 模型 | orig | no_partial | no_partial+dedup_stutter |
| --- | ---: | ---: | ---: |
| fastconformer (nemo) | 8.17 | 8.15 | 7.79 |
| large-v3 | 12.07 | 12.06 | 11.10 |
| omni | 11.86 | 11.83 | 11.42 |
"""

import json, re, sys
from pathlib import Path
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))

from data.corpora import load_corpus
from eval.wer import edits, wer
from utils import normalizer
from model.backends.asr import NeMoASR

def load_stage(ds, stage):
    rows = {}
    for f in sorted((ROOT / "exp/results/predictions-selected" / ds).glob(f"{stage}.*.jsonl")):
        with f.open() as fh:
            for line in fh:
                if line.endswith("\n"):
                    r = json.loads(line)
                    rows[r["id"]] = r
    return rows

def clean_swbd_ref(text: str) -> str:
    # Remove partial words like \-at or at\- and extra whitespace
    t = re.sub(r"\\-\S+|\S+\\-", " ", text)
    return " ".join(t.split())

def dedup_repeats(toks: tuple[str, ...]) -> tuple[str, ...]:
    out = []
    for w in toks:
        if not out or out[-1] != w:
            out.append(w)
    return tuple(out)

def main():
    # 1. Analyze existing FastConformer SWBD-test predictions under different normalizations
    fc_rows = load_stage("SWBD-test", "nemo")
    lv3_rows = load_stage("SWBD-test", "large-v3")
    omni_rows = load_stage("SWBD-test", "omni")

    print("=== EXISTING SWBD-TEST PREDICTIONS UNDER NORMALIZATION VARIANTS ===", flush=True)
    for name, rows in [("fastconformer", fc_rows), ("large-v3", lv3_rows), ("omni", omni_rows)]:
        w_orig = wer(((r["reference"], r["texts"][0]) for r in rows.values()), language="en")
        w_nopartial = wer(((clean_swbd_ref(r["reference"]), r["texts"][0]) for r in rows.values()), language="en")
        # Also dedup consecutive identical words (stutters)
        tot_e = tot_w = 0
        for r in rows.values():
            rt = dedup_repeats(normalizer.wer(clean_swbd_ref(r["reference"]), "en"))
            ht = dedup_repeats(normalizer.wer(r["texts"][0], "en"))
            tot_w += len(rt)
            tot_e += edits(rt, ht)
        w_dedup = f"{100 * tot_e / tot_w:.2f}"
        print(f"  {name:14s}: orig={w_orig}  no_partial={w_nopartial}  no_partial+dedup_stutter={w_dedup}", flush=True)

    # 2. Run parakeet-tdt-0.6b-v2.nemo on full SWBD-test (1766 utts)
    print("\n=== RUNNING PARAKEET-TDT-0.6B-V2 ON SWBD-TEST ===", flush=True)
    model = NeMoASR(str(ROOT / "weights/nemo/parakeet-tdt-0.6b-v2.nemo"), device="cuda-fp16")
    preds = []
    for idx, (uid, audio, sr, ref) in enumerate(load_corpus("SWBD-test", ROOT / "data"), 1):
        hyp = model.asr(audio, sample_rate=sr, n_best=1)[0]
        preds.append({"id": uid, "reference": ref, "hyp": hyp})
        if idx % 200 == 0:
            print(f"  parakeet progress: {idx}/1766", flush=True)

    w_para_orig = wer(((r["reference"], r["hyp"]) for r in preds), language="en")
    w_para_nopartial = wer(((clean_swbd_ref(r["reference"]), r["hyp"]) for r in preds), language="en")
    print(f"  parakeet-tdt-0.6b-v2 SWBD-test (n={len(preds)}): orig={w_para_orig}  no_partial={w_para_nopartial}", flush=True)

    out_path = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/.worktrees/audit-notion-discrepancies/exp/audit_results/exp4a_swbd_parakeet.json")
    out_path.write_text(json.dumps({
        "n": len(preds),
        "parakeet_orig_wer": w_para_orig,
        "parakeet_no_partial_wer": w_para_nopartial,
    }, indent=2))
    print("Saved:", out_path, flush=True)

if __name__ == "__main__":
    main()
