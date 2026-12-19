"""
实验目的：在全量 SWBD-test-HP（1,842 条）上使用官方英语 ASR prompt 运行 Qwen2.5-Omni-7B，复现 Table 2 的 SWBD-test Qwen2.5-Omni 单模型指标。

原始实验结果（swbd_align/logs/t2_omni.log 与 preds/t2_omni7b.jsonl）：
| 模型与配置 | 样本数 | WER (%) |
| --- | ---: | ---: |
| Qwen2.5-Omni-7B（官方英语 ASR prompt） | 1842 | 12.66 |
"""

import json, sys
from pathlib import Path
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
DIR = ROOT / ".worktrees/audit-notion-discrepancies/exp/swbd_align"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))
sys.path.insert(0, str(DIR))

from loader import iter_swbd_hp
from eval.wer import wer
from model.backends.asr import OMNI_ASR_SYSTEM_PROMPT, OMNI_ENGLISH_ASR_PROMPT, QwenOmniASR

def main():
    asr = QwenOmniASR(
        str(ROOT / "weights/qwen-omni-7b"),
        device="cuda:0",
        system_prompt=OMNI_ASR_SYSTEM_PROMPT,
        prompt=OMNI_ENGLISH_ASR_PROMPT,
    )
    out = DIR / "preds/t2_omni7b.jsonl"
    pairs = []
    with out.open("w", encoding="utf-8") as fh:
        for idx, (uid, audio, sr, ref, _) in enumerate(iter_swbd_hp(), 1):
            txt = asr.asr(audio, sample_rate=sr, n_best=1)[0]
            fh.write(json.dumps({"id": uid, "reference": ref, "texts": [txt]}, ensure_ascii=False) + "\n")
            pairs.append((ref, txt))
            if idx % 300 == 0:
                print(f"  omni7b: {idx}/1842", flush=True)
    print(f"=== T2 omni7b: n={len(pairs)} WER={wer(pairs, language='en')} ===", flush=True)

if __name__ == "__main__":
    main()
