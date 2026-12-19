"""
实验目的：直接对 HyPoradise 官方 HP-v0 原始 5-best 候选在 SWBD-test-HP（1,842 条）音频上运行 CosyVoice2 READ 重打分与 top1_weight 扫描，验证原始 N-best 下的重排收益。

原始实验结果（swbd_align/logs/hp_orig_read.log，n=1842）：
| 评估项 | 改选句数 | WER (%) |
| --- | ---: | ---: |
| rank 1 (1st) | — | 15.15 |
| rank 2 (2nd) | — | 15.77 |
| rank 3 | — | 16.25 |
| rank 4 | — | 16.52 |
| rank 5 | — | 16.87 |
| Oracle | — | 11.86 |
| READ (top1_w=1.00) | 913/1842 | 14.12 |
| READ (top1_w=0.99) | 402/1842 | 14.17 |
| READ (top1_w=0.98) | 207/1842 | 14.50 |
| READ (top1_w=0.97) | 105/1842 | 14.78 |
| READ (top1_w=0.95) | 33/1842 | 14.95 |
"""

import json, sys
from pathlib import Path
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
DIR = ROOT / ".worktrees/audit-notion-discrepancies/exp/swbd_align"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model/vendor/CosyVoice"))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))
sys.path.insert(0, str(DIR))

from loader import iter_swbd_hp
from eval.wer import edits, wer
from utils import normalizer
from eval.scoring import READScore
from model.cosyvoice_backend import CosyVoice2AudioGivenText

def main():
    hp_full = json.load((DIR / "hp_test_swbd_full.json").open())
    model = CosyVoice2AudioGivenText(str(ROOT / "weights/CosyVoice2-0.5B"), device="cuda:0")
    scorer = READScore(model)
    out = DIR / "preds/hp_orig_read.jsonl"
    rows = []
    with out.open("w", encoding="utf-8") as fh:
        for idx, (uid, audio, sr, ref, _) in enumerate(iter_swbd_hp(), 1):
            hp_idx = int(uid.split("_")[2])
            cands = hp_full[hp_idx]["input"][:5]
            cache = {}
            scores = []
            for t in cands:
                if t not in cache:
                    cache[t] = float(scorer.score(audio, text=t, sample_rate=sr))
                scores.append(cache[t])
            rec = {"id": uid, "reference": ref, "texts": cands, "scores": scores}
            rows.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 300 == 0:
                print(f"hp_orig_read: {idx}/1842", flush=True)

    print(f"\n=== HP-v0 ORIGINAL 5-BEST ON SWBD-test-HP (n={len(rows)}) ===", flush=True)
    for k in range(5):
        w = wer(((r["reference"], r["texts"][k]) for r in rows), language="en")
        print(f"  rank {k+1}: WER={w}", flush=True)
    ora = wer(((r["reference"], min(r["texts"], key=lambda t: edits(normalizer.wer(r["reference"], "en"), normalizer.wer(t, "en")))) for r in rows), language="en")
    print(f"  oracle: WER={ora}", flush=True)
    for w0 in (1.00, 0.99, 0.98, 0.97, 0.95):
        pairs = []
        changed = 0
        for r in rows:
            adj = [r["scores"][0] * w0] + r["scores"][1:]
            bi = min(range(len(adj)), key=lambda i: adj[i])
            if bi != 0: changed += 1
            pairs.append((r["reference"], r["texts"][bi]))
        print(f"  READ (top1_w={w0:.2f}): changed={changed:4d}/{len(rows)} WER={wer(pairs, language='en')}", flush=True)

if __name__ == "__main__":
    main()
