"""
实验目的：基于 SWBD-test-HP（1,842 条）四路单模型预测，使用开启 text_frontend=True 的 CosyVoice2 计算 Table 2 的 Sen. 与 Seg. 融合 WER。

原始实验结果（swbd_align/logs/t2_sen_seg_fe.log 与 preds/t2_sen_seg_frontend.jsonl，n=1842，text_frontend=True）：
| 系统 / 融合方法 | 单系统 WER (%) | sum_NLL | Seg (base=该系统) WER (%) |
| --- | ---: | ---: | ---: |
| large-v3 | 13.38 | 1361216.0 | 8.45 |
| medium_greedy | 14.31 | 1359920.7 | 9.09 |
| nemo (auto base) | 6.07 | 1298798.3 | 6.31 |
| omni7b | 12.66 | 1319117.4 | 11.16 |
| Sen. (min NLL, bias=1.00) | 7.25 | — | — |
| Sen. (bias=0.95) | 6.14 | — | — |
| Seg. (auto base=nemo) | — | — | 6.31 |
"""

import json, math, sys, time
from pathlib import Path

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
WT = ROOT / ".worktrees/audit-notion-discrepancies"
sys.path.insert(0, str(WT))
sys.path.insert(0, str(ROOT / "model/vendor/CosyVoice"))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))

from eval.wer import wer
from model.cosyvoice_backend import CosyVoice2AudioGivenText
from model.models import Audio
from eval.segments import word_spans, combine_segments
from exp.swbd_align.loader import iter_swbd_hp

SYSTEMS = [
    ("large-v3", "t2_large-v3.jsonl"),
    ("medium_greedy", "t2_medium_greedy_auto.jsonl"),
    ("nemo", "t2_nemo.jsonl"),
    ("omni7b", "t2_omni7b.jsonl"),
]

def main():
    t0 = time.time()
    preds_dir = WT / "exp/swbd_align/preds"
    sys_rows = {}
    for name, fn in SYSTEMS:
        sys_rows[name] = {json.loads(l)["id"]: json.loads(l) for l in (preds_dir / fn).open()}
    model = CosyVoice2AudioGivenText(
        str(ROOT / "weights/CosyVoice2-0.5B"),
        device="cuda:0",
        text_frontend=True,
    )

    items = list(iter_swbd_hp())
    print(f"Loaded {len(items)} SWBD-test-HP items for Table 2 Sen./Seg. (text_frontend=True)", flush=True)

    out_path = preds_dir / "t2_sen_seg_frontend.jsonl"
    rows = []
    with out_path.open("w", encoding="utf-8") as f:
        for idx, (uid, audio, sr, ref, _raw) in enumerate(items, 1):
            scored = []
            totals = []
            raw_texts = [sys_rows[name][uid]["texts"][0] for name, _ in SYSTEMS]
            for t in raw_texts:
                nll, attention, pieces = model.frame_scores(Audio(audio, sr), text=t, align=True)
                scored.append((nll, word_spans(pieces, attention) if pieces else []))
                totals.append(float(nll.sum()))
            best_sen_i = min(range(len(totals)), key=totals.__getitem__)
            row = {
                "id": uid,
                "reference": ref,
                "totals": totals,
                "sen_idx": best_sen_i,
                "sen_text": raw_texts[best_sen_i],
                "combined": [combine_segments(scored, i) for i in range(len(SYSTEMS))],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            if idx % 300 == 0:
                print(f"  [text_frontend=True] {idx}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    print(f"\n=== SWBD-test-HP Table 2 (text_frontend=True, n={len(rows)}) ===", flush=True)
    for i, (name, _) in enumerate(SYSTEMS):
        tot_nll = math.fsum(r["totals"][i] for r in rows)
        w_sys = wer((r["reference"], sys_rows[name][r["id"]]["texts"][0]) for r in rows)
        w_seg = wer((r["reference"], r["combined"][i]) for r in rows)
        print(f"  {name:14s}: WER={w_sys} | sum_NLL={tot_nll:12.1f} | Seg(base={name})={w_seg}", flush=True)
    auto_base = min(range(len(SYSTEMS)), key=lambda i: math.fsum(r["totals"][i] for r in rows))
    w_sen = wer((r["reference"], r["sen_text"]) for r in rows)
    w_seg_auto = wer((r["reference"], r["combined"][auto_base]) for r in rows)
    print(f"  Sen. (min NLL): WER={w_sen}", flush=True)
    print(f"  Seg. (auto base={SYSTEMS[auto_base][0]}): WER={w_seg_auto}", flush=True)

if __name__ == "__main__":
    main()
